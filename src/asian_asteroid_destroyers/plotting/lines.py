# pyright: reportUnknownMemberType=false

from __future__ import annotations

from typing import TYPE_CHECKING

import seaborn as sns

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    from matplotlib.axes import Axes

    from .types import ColorSpec, LineStyle, Marker


def plot_line_series(
    ax: Axes,
    x: npt.NDArray[np.int64] | npt.NDArray[np.float64],
    y: npt.NDArray[np.int64] | npt.NDArray[np.float64],
    *,
    label: str | None = None,
    color: ColorSpec | None = None,
    marker: Marker | None = "o",
    marker_size: float = 5.0,
    line_width: float = 1.75,
    line_style: LineStyle = "solid",
    alpha: float = 1.0,
) -> None:
    _ = sns.lineplot(
        x=x,
        y=y,
        label=label,
        color=color,
        marker=marker,
        markersize=marker_size,
        linewidth=line_width,
        linestyle=line_style,
        alpha=alpha,
        ax=ax,
    )


def plot_horizontal_reference(
    ax: Axes,
    y_value: float,
    *,
    label: str | None = None,
    color: ColorSpec | None = None,
    line_style: LineStyle = "dashed",
    line_width: float = 1.25,
    alpha: float = 0.85,
) -> None:
    _ = ax.axhline(
        y=y_value,
        label=label,
        color=color,
        linestyle=line_style,
        linewidth=line_width,
        alpha=alpha,
    )

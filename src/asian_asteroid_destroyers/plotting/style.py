# pyright: reportUnknownMemberType=false

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from .types import ColorSpec, SeabornContext, SeabornPalette, SeabornStyle


def create_styled_axes(
    *,
    figure_size: tuple[float, float] = (11.0, 6.0),
    style: SeabornStyle = "whitegrid",
    context: SeabornContext = "notebook",
    despine: bool = True,
) -> tuple[Figure, Axes]:
    sns.set_theme(style=style, context=context)
    figure, axes = plt.subplots(
        figsize=figure_size,
        constrained_layout=False,
    )
    if despine:
        sns.despine(ax=axes)
    return figure, axes


def get_palette_colors(
    palette: SeabornPalette,
    count: int,
) -> list[ColorSpec]:
    if count < 0:
        raise ValueError(
            f"Palette color count must be non-negative, got {count}."
        )
    raw_colors = sns.color_palette(palette=palette, n_colors=count)
    colors: list[ColorSpec] = []
    for color in raw_colors:
        colors.append((float(color[0]), float(color[1]), float(color[2])))
    return colors


def configure_axes_labels_and_ticks(
    ax: Axes,
    *,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    integer_x_ticks: bool = False,
    integer_y_ticks: bool = False,
) -> None:
    if title is not None:
        _ = ax.set_title(title)
    if x_label is not None:
        _ = ax.set_xlabel(x_label)
    if y_label is not None:
        _ = ax.set_ylabel(y_label)
    if integer_x_ticks:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if integer_y_ticks:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))


def place_outside_right_legend(
    ax: Axes,
    *,
    title: str | None = "Series",
    bbox_to_anchor: tuple[float, float] = (1.02, 1.0),
    frameon: bool = True,
) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if not handles or not labels:
        return
    if title is not None:
        _ = ax.legend(
            loc="upper left",
            bbox_to_anchor=bbox_to_anchor,
            borderaxespad=0.0,
            frameon=frameon,
            title=title,
        )
    else:
        _ = ax.legend(
            loc="upper left",
            bbox_to_anchor=bbox_to_anchor,
            borderaxespad=0.0,
            frameon=frameon,
        )


def save_and_close_figure(
    figure: Figure,
    output_path: Path,
    *,
    dpi: int = 300,
    bbox_inches: str = "tight",
) -> None:
    if dpi <= 0:
        raise ValueError(f"dpi must be a positive integer, got {dpi}.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=dpi,
        bbox_inches=bbox_inches,
    )
    plt.close(figure)


def apply_sequence_colors(
    colors: Sequence[ColorSpec],
    count: int,
) -> list[ColorSpec]:
    if len(colors) < count:
        raise ValueError(
            f"Expected at least {count} colors, got {len(colors)}."
        )
    return list(colors[:count])

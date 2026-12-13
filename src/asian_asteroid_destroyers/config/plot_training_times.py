from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .parsers import (
    parse_bool,
    parse_non_negative_float,
    parse_positive_int,
    parse_seaborn_context,
    parse_seaborn_palette,
    parse_seaborn_style,
)
from .toml_tables import load_tool_table
from .toml_values import (
    require_bool,
    require_non_empty_str,
    require_positive_float,
    require_positive_int,
    require_seaborn_context,
    require_seaborn_palette,
    require_seaborn_style,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

    from asian_asteroid_destroyers.plotting import (
        SeabornContext,
        SeabornPalette,
        SeabornStyle,
    )


@dataclass(frozen=True)
class PlotTrainingTimesDefaults:
    output_path: Path
    title: str
    x_label: str
    y_label: str
    figure_width: float
    figure_height: float
    dpi: int
    style: SeabornStyle
    context: SeabornContext
    palette: SeabornPalette
    show_mean: bool


@dataclass(frozen=True)
class PlotTrainingTimesArgs:
    input_paths: tuple[Path, ...]
    labels: tuple[str, ...]
    output_path: Path
    title: str
    x_label: str
    y_label: str
    figure_width: float
    figure_height: float
    dpi: int
    style: SeabornStyle
    context: SeabornContext
    palette: SeabornPalette
    show_mean: bool


def load_plot_training_times_defaults(
    config_path: str | os.PathLike[str] = "pyproject.toml",
) -> PlotTrainingTimesDefaults:
    shared_label = "tool.plot"
    script_label = "tool.plot.training_times"
    shared_table = load_tool_table(config_path, ("plot",))
    script_table = load_tool_table(config_path, ("plot", "training_times"))

    style = require_seaborn_style(shared_table, "style", shared_label)
    context = require_seaborn_context(shared_table, "context", shared_label)
    palette = require_seaborn_palette(shared_table, "palette", shared_label)

    figure_width = require_positive_float(
        shared_table,
        "figure_width",
        shared_label,
    )
    figure_height = require_positive_float(
        shared_table,
        "figure_height",
        shared_label,
    )
    dpi = require_positive_int(shared_table, "dpi", shared_label)

    output_path_str = require_non_empty_str(
        script_table,
        "output_path",
        script_label,
    )
    title = require_non_empty_str(script_table, "title", script_label)
    x_label = require_non_empty_str(script_table, "x_label", script_label)
    y_label = require_non_empty_str(script_table, "y_label", script_label)

    show_mean = require_bool(script_table, "show_mean", script_label)

    return PlotTrainingTimesDefaults(
        output_path=Path(output_path_str),
        title=title,
        x_label=x_label,
        y_label=y_label,
        figure_width=figure_width,
        figure_height=figure_height,
        dpi=dpi,
        style=style,
        context=context,
        palette=palette,
        show_mean=show_mean,
    )


def _build_parser(
    defaults: PlotTrainingTimesDefaults,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot per-generation training times and mean runtime from one or "
            "more Parquet files."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    _ = parser.add_argument(
        "--input-paths",
        nargs="+",
        required=True,
        type=str,
        help="One or more Parquet files containing training time records",
    )
    _ = parser.add_argument(
        "--labels",
        nargs="+",
        type=str,
        help="Optional legend labels matching the input Parquet files",
    )
    _ = parser.add_argument(
        "--output-path",
        type=str,
        default=str(defaults.output_path),
        help="Output image path (e.g., training_times.png, .svg, .pdf)",
    )
    _ = parser.add_argument(
        "--title",
        type=str,
        default=defaults.title,
        help="Plot title",
    )
    _ = parser.add_argument(
        "--x-label",
        type=str,
        default=defaults.x_label,
        help="X-axis label",
    )
    _ = parser.add_argument(
        "--y-label",
        type=str,
        default=defaults.y_label,
        help="Y-axis label",
    )
    _ = parser.add_argument(
        "--figure-width",
        type=parse_non_negative_float,
        default=defaults.figure_width,
        help="Figure width in inches",
    )
    _ = parser.add_argument(
        "--figure-height",
        type=parse_non_negative_float,
        default=defaults.figure_height,
        help="Figure height in inches",
    )
    _ = parser.add_argument(
        "--dpi",
        type=parse_positive_int,
        default=defaults.dpi,
        help="Output resolution in dots per inch",
    )
    _ = parser.add_argument(
        "--style",
        type=parse_seaborn_style,
        default=defaults.style,
        help="Seaborn theme style (e.g., whitegrid, darkgrid, ticks)",
    )
    _ = parser.add_argument(
        "--context",
        type=parse_seaborn_context,
        default=defaults.context,
        help="Seaborn scale context (e.g., paper, notebook, talk)",
    )
    _ = parser.add_argument(
        "--palette",
        type=parse_seaborn_palette,
        default=defaults.palette,
        help="Seaborn color palette (e.g., colorblind, deep6, bright)",
    )
    _ = parser.add_argument(
        "--show-mean",
        type=parse_bool,
        default=defaults.show_mean,
        help=(
            "Display dashed horizontal average training time lines "
            + "(true/false)"
        ),
    )
    return parser


def get_plot_training_times_args(
    baseline: PlotTrainingTimesDefaults | None = None,
    config_path: str | os.PathLike[str] = "pyproject.toml",
    argv: Sequence[str] | None = None,
) -> PlotTrainingTimesArgs:
    resolved_defaults = (
        baseline
        if baseline is not None
        else load_plot_training_times_defaults(config_path)
    )
    parser = _build_parser(resolved_defaults)
    namespace = parser.parse_args(args=argv)

    raw_input_paths: list[str] = (  # pyright: ignore[reportAny]
        namespace.input_paths
    )
    raw_labels: list[str] | None = (  # pyright: ignore[reportAny]
        namespace.labels
    )
    output_path_str: str = namespace.output_path  # pyright: ignore[reportAny]
    title: str = namespace.title  # pyright: ignore[reportAny]
    x_label: str = namespace.x_label  # pyright: ignore[reportAny]
    y_label: str = namespace.y_label  # pyright: ignore[reportAny]
    figure_width: float = (  # pyright: ignore[reportAny]
        namespace.figure_width
    )
    figure_height: float = (  # pyright: ignore[reportAny]
        namespace.figure_height
    )
    dpi: int = namespace.dpi  # pyright: ignore[reportAny]
    style: SeabornStyle = namespace.style  # pyright: ignore[reportAny]
    context: SeabornContext = namespace.context  # pyright: ignore[reportAny]
    palette: SeabornPalette = namespace.palette  # pyright: ignore[reportAny]
    show_mean: bool = namespace.show_mean  # pyright: ignore[reportAny]

    input_paths = tuple(Path(path) for path in raw_input_paths)
    if not input_paths:
        raise ValueError("At least one input Parquet file must be provided.")

    labels = (
        tuple(raw_labels)
        if raw_labels is not None
        else tuple(path.name for path in input_paths)
    )

    if len(labels) != len(input_paths):
        raise ValueError(
            f"Number of labels ({len(labels)}) must match number of input "
            + f"Parquet files ({len(input_paths)})."
        )

    return PlotTrainingTimesArgs(
        input_paths=input_paths,
        labels=labels,
        output_path=Path(output_path_str),
        title=title,
        x_label=x_label,
        y_label=y_label,
        figure_width=figure_width,
        figure_height=figure_height,
        dpi=dpi,
        style=style,
        context=context,
        palette=palette,
        show_mean=show_mean,
    )

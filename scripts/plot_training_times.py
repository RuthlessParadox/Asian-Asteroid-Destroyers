from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from asian_asteroid_destroyers.config import get_plot_training_times_args
from asian_asteroid_destroyers.plotting import (
    configure_axes_labels_and_ticks,
    create_styled_axes,
    get_palette_colors,
    place_outside_right_legend,
    plot_horizontal_reference,
    plot_line_series,
    save_and_close_figure,
)

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt

    from asian_asteroid_destroyers.config import PlotTrainingTimesArgs

_REQUIRED_COLUMNS: tuple[str, str] = ("generation", "training_time")


@dataclass(frozen=True)
class _RunTrainingTimes:
    label: str
    source_path: Path
    generations: npt.NDArray[np.int64]
    training_times: npt.NDArray[np.float64]
    mean_training_time: float


def _load_run_training_times(
    times_path: Path,
    label: str,
) -> _RunTrainingTimes:
    if not times_path.is_file():
        raise FileNotFoundError(
            f"Training times Parquet file not found: {times_path}"
        )

    times = pl.read_parquet(
        times_path,  # type: ignore[bad-argument-type]
    )
    missing_columns = [
        column for column in _REQUIRED_COLUMNS if column not in times.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Parquet file '{times_path}' is missing required columns: "
            + f"{missing_columns}. Found columns: {times.columns}"
        )

    if times.is_empty():
        raise ValueError(
            f"Parquet file '{times_path}' contains no rows to plot."
        )

    cleaned = (
        times.select(
            pl.col("generation").cast(pl.Int64),
            pl.col("training_time").cast(pl.Float64),
        )
        .filter(
            pl.col("generation").is_not_null()
            & pl.col("training_time").is_not_null()
            & pl.col("training_time").is_finite()
        )
        .sort("generation")
    )

    if cleaned.is_empty():
        raise ValueError(
            f"Parquet file '{times_path}' has no valid non-null, finite rows "
            + "after filtering."
        )

    generations: npt.NDArray[np.int64] = cleaned["generation"].to_numpy()
    training_times: npt.NDArray[np.float64] = cleaned[
        "training_time"
    ].to_numpy()
    mean_training_time = float(np.mean(training_times))

    return _RunTrainingTimes(
        label=label,
        source_path=times_path,
        generations=generations,
        training_times=training_times,
        mean_training_time=mean_training_time,
    )


def _plot_training_times(args: PlotTrainingTimesArgs) -> None:
    runs = [
        _load_run_training_times(times_path=path, label=label)
        for path, label in zip(args.input_paths, args.labels)
    ]
    figure, axes = create_styled_axes(
        figure_size=(args.figure_width, args.figure_height),
        style=args.style,
        context="notebook",
        despine=True,
    )
    palette_colors = get_palette_colors(args.palette, len(runs))

    for run, color in zip(runs, palette_colors):
        plot_line_series(
            axes,
            run.generations,
            run.training_times,
            label=run.label,
            color=color,
            marker="o",
            marker_size=5.0,
            line_width=1.75,
            line_style="dashed",
        )
        if args.show_mean:
            plot_horizontal_reference(
                axes,
                run.mean_training_time,
                label=f"{run.label} mean ({run.mean_training_time:.2f}s)",
                color=color,
                line_style="dashed",
                line_width=1.25,
                alpha=0.85,
            )

    configure_axes_labels_and_ticks(
        axes,
        title=args.title,
        x_label=args.x_label,
        y_label=args.y_label,
        integer_x_ticks=True,
    )
    place_outside_right_legend(axes, title="Series")
    save_and_close_figure(figure, args.output_path, dpi=args.dpi)


def main() -> None:
    args = get_plot_training_times_args()
    _plot_training_times(args)


if __name__ == "__main__":
    main()

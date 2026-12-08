from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from matplotlib.ticker import MaxNLocator

from asian_asteroid_destroyers.config import get_plot_training_times_args

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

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


def _create_training_time_figure(
    runs: list[_RunTrainingTimes],
    args: PlotTrainingTimesArgs,
) -> tuple[Figure, Axes]:
    sns.set_theme(style=args.style, context="notebook")

    figure, axes = plt.subplots(
        figsize=(args.figure_width, args.figure_height),
        constrained_layout=False,
    )

    palette_colors = sns.color_palette(
        palette=args.palette,
        n_colors=len(runs),
    )

    for run, color in zip(runs, palette_colors):
        _ = sns.lineplot(
            x=run.generations,
            y=run.training_times,
            marker="o",
            markersize=5,
            linewidth=1.75,
            color=color,
            label=run.label,
            ax=axes,
        )

        if args.show_mean:
            _ = axes.axhline(
                y=run.mean_training_time,
                color=color,
                linestyle="--",
                linewidth=1.25,
                alpha=0.85,
                label=f"{run.label} mean ({run.mean_training_time:.2f}s)",
            )

    _ = axes.set_title(args.title)
    _ = axes.set_xlabel(args.x_label)
    _ = axes.set_ylabel(args.y_label)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    _ = axes.legend(
        title="Series",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=True,
    )
    sns.despine(ax=axes)

    return figure, axes


def _save_figure(
    figure: Figure,
    output_path: Path,
    dpi: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight",
    )
    plt.close(figure)


def _run_plot(args: PlotTrainingTimesArgs) -> None:
    runs = [
        _load_run_training_times(times_path=path, label=label)
        for path, label in zip(args.input_paths, args.labels)
    ]
    figure, _axes = _create_training_time_figure(runs=runs, args=args)
    _save_figure(
        figure=figure,
        output_path=args.output_path,
        dpi=args.dpi,
    )
    print(f"Saved training times plot to: {args.output_path}")


def main() -> None:
    args = get_plot_training_times_args()
    _run_plot(args)


if __name__ == "__main__":
    main()

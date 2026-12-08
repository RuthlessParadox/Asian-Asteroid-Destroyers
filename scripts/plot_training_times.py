from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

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
from asian_asteroid_destroyers.telemetry import (
    ParquetLazySeriesReader,
    PolarsSummaryExtractor,
    SeriesColumnSpec,
)

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    import numpy.typing as npt

    from asian_asteroid_destroyers.config import PlotTrainingTimesArgs
    from asian_asteroid_destroyers.telemetry import (
        LazySeriesReader,
        LazySummaryExtractor,
    )

_TRAINING_TIME_COLUMNS = SeriesColumnSpec(
    step_column="generation",
    value_column="training_time",
)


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
    reader: LazySeriesReader,
    extractor: LazySummaryExtractor,
) -> _RunTrainingTimes:
    series = reader.load_series(
        source=times_path,
        spec=_TRAINING_TIME_COLUMNS,
    )
    summary = extractor.extract_from_series(series)

    return _RunTrainingTimes(
        label=label,
        source_path=times_path,
        generations=series.steps,
        training_times=series.values,
        mean_training_time=summary.mean,
    )


def _plot_training_times(
    args: PlotTrainingTimesArgs,
    reader: LazySeriesReader | None = None,
    extractor: LazySummaryExtractor | None = None,
) -> None:
    resolved_reader = (
        reader if reader is not None else ParquetLazySeriesReader()
    )
    resolved_extractor = (
        extractor if extractor is not None else PolarsSummaryExtractor()
    )

    runs = [
        _load_run_training_times(
            times_path=path,
            label=label,
            reader=resolved_reader,
            extractor=resolved_extractor,
        )
        for path, label in zip(args.input_paths, args.labels)
    ]

    figure, axes = create_styled_axes(
        figure_size=(args.figure_width, args.figure_height),
        style=args.style,
        context=args.context,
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
            line_style="solid",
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

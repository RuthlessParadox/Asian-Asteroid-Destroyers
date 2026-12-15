# pyright: reportUnknownMemberType=false

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba

from asian_asteroid_destroyers.plotting import (
    plot_horizontal_reference,
    plot_line_series,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D

    from asian_asteroid_destroyers.plotting import ColorSpec, LineStyle, Marker


@pytest.fixture(autouse=True)
def restore_rc_params() -> Generator[None, None, None]:
    matplotlib.use("Agg", force=True)
    snapshot = plt.rcParams.copy()
    try:
        yield
    finally:
        plt.rcParams.clear()
        plt.rcParams.update(snapshot)
        matplotlib.use("Agg", force=True)


@pytest.fixture
def ax() -> Iterator[Axes]:
    fig, axes = plt.subplots()
    try:
        yield axes
    finally:
        plt.close(fig)


def _latest_line(axes: Axes) -> Line2D:
    assert len(axes.lines) > 0
    return axes.lines[-1]


def test_plot_line_series_defaults_float64(ax: Axes) -> None:
    x = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    y = np.array([1.5, 2.5, 2.0, 4.0], dtype=np.float64)

    plot_line_series(ax, x, y)

    line = _latest_line(ax)
    assert np.allclose(line.get_xdata(), x)
    assert np.allclose(line.get_ydata(), y)
    assert line.get_marker() == "o"
    assert line.get_markersize() == pytest.approx(5.0)
    assert line.get_linewidth() == pytest.approx(1.75)
    assert line.get_linestyle() == "-"
    assert line.get_alpha() == pytest.approx(1.0)
    assert cast(str, line.get_label()).startswith("_")


def test_plot_line_series_defaults_int64(ax: Axes) -> None:
    x = np.array([1, 2, 3], dtype=np.int64)
    y = np.array([10, 20, 30], dtype=np.int64)

    plot_line_series(ax, x, y)

    line = _latest_line(ax)
    assert np.array_equal(line.get_xdata(), x)
    assert np.array_equal(line.get_ydata(), y)


def test_plot_line_series_mixed_int64_and_float64(ax: Axes) -> None:
    x_int = np.array([0, 1, 2], dtype=np.int64)
    y_float = np.array([1.25, 2.5, 3.75], dtype=np.float64)

    plot_line_series(ax, x_int, y_float)
    first_line = _latest_line(ax)
    assert np.array_equal(first_line.get_xdata(), x_int)
    assert np.allclose(first_line.get_ydata(), y_float)

    x_float = np.array([0.5, 1.5, 2.5], dtype=np.float64)
    y_int = np.array([4, 8, 12], dtype=np.int64)

    plot_line_series(ax, x_float, y_int)
    second_line = _latest_line(ax)
    assert np.allclose(second_line.get_xdata(), x_float)
    assert np.array_equal(second_line.get_ydata(), y_int)


@pytest.mark.parametrize(
    ("line_style", "expected_ls"),
    [
        ("dashed", "--"),
        ("dotted", ":"),
        ("None", "None"),
    ],
)
def test_plot_line_series_line_styles(
    ax: Axes,
    line_style: LineStyle,
    expected_ls: str,
) -> None:
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    plot_line_series(ax, x, y, line_style=line_style)

    line = _latest_line(ax)
    assert line.get_linestyle() == expected_ls


@pytest.mark.parametrize(
    ("marker", "expected_marker"),
    [
        ("s", "s"),
        ("^", "^"),
        ("None", "None"),
        (None, "None"),
    ],
)
def test_plot_line_series_markers(
    ax: Axes,
    marker: Marker | None,
    expected_marker: str,
) -> None:
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    y = np.array([2.0, 4.0, 6.0], dtype=np.float64)

    plot_line_series(ax, x, y, marker=marker)

    line = _latest_line(ax)
    assert line.get_marker() == expected_marker


@pytest.mark.parametrize(
    "color",
    [
        "red",
        (0.2, 0.4, 0.6),
        (0.2, 0.4, 0.6, 0.5),
    ],
)
def test_plot_line_series_colors(ax: Axes, color: ColorSpec) -> None:
    x = np.array([0.0, 1.0], dtype=np.float64)
    y = np.array([0.0, 1.0], dtype=np.float64)

    plot_line_series(ax, x, y, color=color)

    line = _latest_line(ax)
    assert to_rgba(line.get_color()) == pytest.approx(to_rgba(color))


def test_plot_line_series_explicit_options(ax: Axes) -> None:
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    y = np.array([3.0, 1.0, 4.0], dtype=np.float64)

    plot_line_series(
        ax,
        x,
        y,
        label="asteroid count",
        color="teal",
        marker="D",
        marker_size=8.5,
        line_width=3.0,
        line_style="dashdot",
        alpha=0.6,
    )

    line = _latest_line(ax)
    assert line.get_label() == "asteroid count"
    assert to_rgba(line.get_color()) == pytest.approx(to_rgba("teal"))
    assert line.get_marker() == "D"
    assert line.get_markersize() == pytest.approx(8.5)
    assert line.get_linewidth() == pytest.approx(3.0)
    assert line.get_linestyle() == "-."
    assert line.get_alpha() == pytest.approx(0.6)


def test_plot_line_series_multiple_calls_accumulate(ax: Axes) -> None:
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    y1 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    y2 = np.array([3.0, 2.0, 1.0], dtype=np.float64)

    plot_line_series(ax, x, y1, label="first")
    count_after_first = len(ax.lines)
    plot_line_series(ax, x, y2, label="second")

    assert len(ax.lines) > count_after_first
    assert np.allclose(_latest_line(ax).get_ydata(), y2)
    assert _latest_line(ax).get_label() == "second"


def test_plot_line_series_empty_arrays(ax: Axes) -> None:
    x = np.array([], dtype=np.float64)
    y = np.array([], dtype=np.float64)

    plot_line_series(ax, x, y)

    assert len(ax.lines) == 0


def test_plot_line_series_single_point(ax: Axes) -> None:
    x = np.array([5], dtype=np.int64)
    y = np.array([42], dtype=np.int64)

    plot_line_series(ax, x, y, marker="o")

    line = _latest_line(ax)
    assert np.array_equal(line.get_xdata(), x)
    assert np.array_equal(line.get_ydata(), y)
    assert line.get_marker() == "o"


def test_plot_line_series_mismatched_lengths_raises(ax: Axes) -> None:
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    y = np.array([1.0, 2.0], dtype=np.float64)

    with pytest.raises(ValueError):
        plot_line_series(ax, x, y)


def test_plot_horizontal_reference_defaults(ax: Axes) -> None:
    plot_horizontal_reference(ax, 10.5)

    line = _latest_line(ax)
    assert np.allclose(line.get_ydata(), [10.5, 10.5])
    assert line.get_linestyle() == "--"
    assert line.get_linewidth() == pytest.approx(1.25)
    assert line.get_alpha() == pytest.approx(0.85)
    assert cast(str, line.get_label()).startswith("_")


@pytest.mark.parametrize("y_value", [0.0, -25.5])
def test_plot_horizontal_reference_values(ax: Axes, y_value: float) -> None:
    plot_horizontal_reference(ax, y_value)

    line = _latest_line(ax)
    assert np.allclose(line.get_ydata(), [y_value, y_value])


@pytest.mark.parametrize(
    ("line_style", "expected_ls"),
    [
        ("solid", "-"),
        ("dotted", ":"),
        ("None", "None"),
    ],
)
def test_plot_horizontal_reference_line_styles(
    ax: Axes,
    line_style: LineStyle,
    expected_ls: str,
) -> None:
    plot_horizontal_reference(ax, 5.0, line_style=line_style)

    line = _latest_line(ax)
    assert line.get_linestyle() == expected_ls


def test_plot_horizontal_reference_explicit_options(ax: Axes) -> None:
    plot_horizontal_reference(
        ax,
        7.25,
        label="threshold",
        color=(0.8, 0.1, 0.2, 0.9),
        line_style="dashdot",
        line_width=2.5,
        alpha=0.4,
    )

    line = _latest_line(ax)
    assert line.get_label() == "threshold"
    assert to_rgba(line.get_color()) == pytest.approx(
        to_rgba((0.8, 0.1, 0.2, 0.9))
    )
    assert line.get_linestyle() == "-."
    assert line.get_linewidth() == pytest.approx(2.5)
    assert line.get_alpha() == pytest.approx(0.4)


def test_plot_horizontal_reference_alongside_line_series(ax: Axes) -> None:
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    y = np.array([2.0, 5.0, 8.0], dtype=np.float64)

    plot_line_series(ax, x, y, label="series")
    plot_horizontal_reference(ax, 5.0, label="mean")

    assert len(ax.lines) >= 2
    assert np.allclose(_latest_line(ax).get_ydata(), [5.0, 5.0])
    assert _latest_line(ax).get_label() == "mean"

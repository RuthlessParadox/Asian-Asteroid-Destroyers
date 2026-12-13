# pyright: reportUnknownMemberType=false

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import pytest
from matplotlib.ticker import MaxNLocator

from asian_asteroid_destroyers.plotting import (
    apply_sequence_colors,
    configure_axes_labels_and_ticks,
    create_styled_axes,
    get_palette_colors,
    place_outside_right_legend,
    save_and_close_figure,
)

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from asian_asteroid_destroyers.plotting import (
        ColorSpec,
        SeabornContext,
        SeabornPalette,
        SeabornStyle,
    )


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
def close_figures() -> Generator[list[Figure], None, None]:
    created: list[Figure] = []
    yield created
    for fig in created:
        if plt.fignum_exists(fig.number):
            plt.close(fig)


@pytest.fixture
def axes_pair(close_figures: list[Figure]) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    close_figures.append(fig)
    return fig, ax


def test_create_styled_axes_defaults(close_figures: list[Figure]) -> None:
    fig, ax = create_styled_axes()
    close_figures.append(fig)

    assert tuple(
        fig.get_size_inches()  # pyright: ignore[reportUnknownArgumentType]
    ) == pytest.approx((11.0, 6.0))
    assert not fig.get_constrained_layout()
    assert ax.spines["top"].get_visible() is False
    assert ax.spines["right"].get_visible() is False
    assert ax.spines["left"].get_visible() is True
    assert ax.spines["bottom"].get_visible() is True


@pytest.mark.parametrize("despine", [True, False])
def test_create_styled_axes_despine(
    close_figures: list[Figure],
    despine: bool,
) -> None:
    fig, ax = create_styled_axes(despine=despine)
    close_figures.append(fig)

    expected_visible = not despine
    assert ax.spines["top"].get_visible() is expected_visible
    assert ax.spines["right"].get_visible() is expected_visible


@pytest.mark.parametrize(
    ("style", "context", "figure_size"),
    [
        ("white", "paper", (8.0, 5.0)),
        ("dark", "talk", (10.0, 6.0)),
        ("darkgrid", "poster", (12.0, 8.0)),
        ("ticks", "notebook", (7.5, 4.5)),
    ],
)
def test_create_styled_axes_custom_options(
    close_figures: list[Figure],
    style: SeabornStyle,
    context: SeabornContext,
    figure_size: tuple[float, float],
) -> None:
    fig, ax = create_styled_axes(
        figure_size=figure_size,
        style=style,
        context=context,
    )
    close_figures.append(fig)

    assert tuple(
        fig.get_size_inches()  # pyright: ignore[reportUnknownArgumentType]
    ) == pytest.approx(figure_size)
    assert ax.figure is fig


@pytest.mark.parametrize(
    ("palette", "count"),
    [
        ("deep", 1),
        ("colorblind", 4),
        ("muted6", 6),
        ("pastel", 10),
    ],
)
def test_get_palette_colors_returns_rgb_tuples(
    palette: SeabornPalette,
    count: int,
) -> None:
    colors = get_palette_colors(palette, count)

    assert len(colors) == count
    for color in colors:
        assert isinstance(color, tuple)
        assert len(color) == 3
        for channel in color:
            assert isinstance(channel, float)
            assert 0.0 <= channel <= 1.0


def test_get_palette_colors_zero_count() -> None:
    assert get_palette_colors("deep", 0) == []


@pytest.mark.parametrize("count", [-1, -5])
def test_get_palette_colors_negative_count_raises(count: int) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        _ = get_palette_colors("deep", count)


def test_configure_axes_labels_and_ticks_sets_labels_and_title(
    axes_pair: tuple[Figure, Axes],
) -> None:
    _, ax = axes_pair

    configure_axes_labels_and_ticks(
        ax,
        title="Asteroid Counts",
        x_label="Semi-major Axis (AU)",
        y_label="Object Count",
    )

    assert ax.get_title() == "Asteroid Counts"
    assert ax.get_xlabel() == "Semi-major Axis (AU)"
    assert ax.get_ylabel() == "Object Count"


def test_configure_axes_labels_and_ticks_none_preserves_existing(
    axes_pair: tuple[Figure, Axes],
) -> None:
    _, ax = axes_pair
    _ = ax.set_title("Initial Title")
    _ = ax.set_xlabel("Initial X")
    _ = ax.set_ylabel("Initial Y")

    configure_axes_labels_and_ticks(
        ax,
        title=None,
        x_label=None,
        y_label=None,
        integer_x_ticks=False,
        integer_y_ticks=False,
    )

    assert ax.get_title() == "Initial Title"
    assert ax.get_xlabel() == "Initial X"
    assert ax.get_ylabel() == "Initial Y"


@pytest.mark.parametrize(
    ("integer_x", "integer_y"),
    [
        (True, False),
        (False, True),
        (True, True),
    ],
)
def test_configure_axes_labels_and_ticks_integer_locators_after_draw(
    axes_pair: tuple[Figure, Axes],
    integer_x: bool,
    integer_y: bool,
) -> None:
    fig, ax = axes_pair
    _ = ax.plot([0.0, 1.3, 2.7, 4.2], [0.0, 1.25, 2.5, 3.75])

    configure_axes_labels_and_ticks(
        ax,
        integer_x_ticks=integer_x,
        integer_y_ticks=integer_y,
    )
    fig.canvas.draw()

    if integer_x:
        assert isinstance(ax.xaxis.get_major_locator(), MaxNLocator)
        assert all(
            float(
                tick  # pyright: ignore[reportAny]
            ).is_integer()
            for tick in ax.get_xticks()  # pyright: ignore[reportAny]
        )

    if integer_y:
        assert isinstance(ax.yaxis.get_major_locator(), MaxNLocator)
        assert all(
            float(
                tick  # pyright: ignore[reportAny]
            ).is_integer()
            for tick in ax.get_yticks()  # pyright: ignore[reportAny]
        )


def test_place_outside_right_legend_no_handles_is_noop(
    axes_pair: tuple[Figure, Axes],
) -> None:
    _, ax = axes_pair
    _ = ax.plot([1, 2, 3], [4, 5, 6])

    place_outside_right_legend(ax)

    assert ax.get_legend() is None


def test_place_outside_right_legend_ignores_unlabeled_and_private_series(
    axes_pair: tuple[Figure, Axes],
) -> None:
    _, ax = axes_pair
    _ = ax.plot([1, 2], [1, 2], label="Visible Series")
    _ = ax.plot([1, 2], [2, 1])
    _ = ax.plot([1, 2], [1.5, 1.5], label="_nolegend_")

    place_outside_right_legend(ax)

    legend = ax.get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == [
        "Visible Series"
    ]


@pytest.mark.parametrize(
    ("title", "expected_title", "frame_on"),
    [
        ("Classes", "Classes", True),
        (None, "", False),
    ],
)
def test_place_outside_right_legend_title_and_frame(
    axes_pair: tuple[Figure, Axes],
    title: str | None,
    expected_title: str,
    frame_on: bool,
) -> None:
    _, ax = axes_pair
    _ = ax.plot([1, 2], [3, 4], label="Alpha")
    _ = ax.plot([1, 2], [4, 3], label="Beta")

    place_outside_right_legend(
        ax,
        title=title,
        bbox_to_anchor=(1.05, 0.9),
        frameon=frame_on,
    )

    legend = ax.get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == [
        "Alpha",
        "Beta",
    ]
    assert legend.get_title().get_text() == expected_title
    assert legend.get_frame_on() is frame_on


def test_save_and_close_figure_writes_file_and_closes(
    tmp_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    _ = ax.plot([0, 1], [1, 0], label="line")
    fig_number = fig.number
    assert plt.fignum_exists(fig_number)

    output_file = tmp_path / "nested" / "directory" / "plot.png"
    save_and_close_figure(fig, output_file, dpi=72, bbox_inches="tight")

    assert output_file.is_file()
    assert output_file.stat().st_size > 0
    assert not plt.fignum_exists(fig_number)


@pytest.mark.parametrize("dpi", [0, -1, -300])
def test_save_and_close_figure_invalid_dpi_raises(
    close_figures: list[Figure],
    tmp_path: Path,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    close_figures.append(fig)
    _ = ax.plot([0, 1], [0, 1])

    output_file = tmp_path / "should_not_exist.png"
    with pytest.raises(ValueError, match="dpi"):
        save_and_close_figure(fig, output_file, dpi=dpi)

    assert not output_file.exists()
    assert plt.fignum_exists(fig.number)


def test_apply_sequence_colors_slices_and_returns_new_list() -> None:
    source: list[ColorSpec] = [
        (0.1, 0.2, 0.3),
        (0.4, 0.5, 0.6),
        "#ff0000",
        (0.0, 1.0, 0.0, 0.5),
    ]
    snapshot = list(source)

    result = apply_sequence_colors(source, 2)

    assert result == [(0.1, 0.2, 0.3), (0.4, 0.5, 0.6)]
    assert result is not source
    result.append("#00ff00")
    assert source == snapshot


def test_apply_sequence_colors_exact_length_and_zero_count() -> None:
    source: tuple[ColorSpec, ColorSpec] = ("red", "blue")

    assert apply_sequence_colors(source, 2) == ["red", "blue"]
    assert apply_sequence_colors(source, 0) == []
    assert apply_sequence_colors([], 0) == []


@pytest.mark.parametrize(
    ("colors", "count"),
    [
        ([], 1),
        (["#112233"], 2),
        ([(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], 3),
    ],
)
def test_apply_sequence_colors_insufficient_colors_raises(
    colors: list[ColorSpec],
    count: int,
) -> None:
    with pytest.raises(ValueError, match="Expected at least"):
        _ = apply_sequence_colors(colors, count)

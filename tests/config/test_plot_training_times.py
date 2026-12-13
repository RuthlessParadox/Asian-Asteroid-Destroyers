from pathlib import Path
from typing import cast

import pytest

from asian_asteroid_destroyers.config import (
    PlotTrainingTimesArgs,
    PlotTrainingTimesDefaults,
    get_plot_training_times_args,
    load_plot_training_times_defaults,
)
from asian_asteroid_destroyers.plotting import (
    SeabornContext,
    SeabornPalette,
    SeabornStyle,
)

_VALID_TOML = """
[tool.plot]
style = "whitegrid"
context = "notebook"
palette = "colorblind"
figure_width = 8.0
figure_height = 5.0
dpi = 150

[tool.plot.training_times]
output_path = "artifacts/training_times.png"
title = "Training Times per Generation"
x_label = "Generation"
y_label = "Seconds"
show_mean = true
"""


def _write_toml(
    tmp_path: Path,
    content: str,
    filename: str = "pyproject.toml",
) -> Path:
    config_file = tmp_path / filename
    _ = config_file.write_text(content, encoding="utf-8")
    return config_file


def _make_defaults(
    *,
    output_path: Path | None = None,
    title: str = "Default Title",
    x_label: str = "Default X",
    y_label: str = "Default Y",
    figure_width: float = 10.0,
    figure_height: float = 6.0,
    dpi: int = 100,
    style: str = "ticks",
    context: str = "paper",
    palette: str = "deep",
    show_mean: bool = False,
) -> PlotTrainingTimesDefaults:
    return PlotTrainingTimesDefaults(
        output_path=(
            output_path
            if output_path is not None
            else Path("default_output.png")
        ),
        title=title,
        x_label=x_label,
        y_label=y_label,
        figure_width=figure_width,
        figure_height=figure_height,
        dpi=dpi,
        style=cast(SeabornStyle, style),
        context=cast(SeabornContext, context),
        palette=cast(SeabornPalette, palette),
        show_mean=show_mean,
    )


def test_load_defaults_valid_toml_from_path(tmp_path: Path) -> None:
    config_path = _write_toml(tmp_path, _VALID_TOML)

    defaults = load_plot_training_times_defaults(config_path)

    assert defaults == PlotTrainingTimesDefaults(
        output_path=Path("artifacts/training_times.png"),
        title="Training Times per Generation",
        x_label="Generation",
        y_label="Seconds",
        figure_width=8.0,
        figure_height=5.0,
        dpi=150,
        style="whitegrid",
        context="notebook",
        palette="colorblind",
        show_mean=True,
    )


def test_load_defaults_accepts_str_path_and_normalizes_values(
    tmp_path: Path,
) -> None:
    toml_content = """\
    [tool.plot]
    style = "  DARKGRID "
    context = " Talk "
    palette = " Deep6 "
    figure_width = 7
    figure_height = 4
    dpi = 300
    
    [tool.plot.training_times]
    output_path = "output/times.svg"
    title = "Run Times"
    x_label = "Step"
    y_label = "Time (s)"
    show_mean = false
    """
    config_path = _write_toml(tmp_path, toml_content)

    defaults = load_plot_training_times_defaults(str(config_path))

    assert defaults.style == "darkgrid"
    assert defaults.context == "talk"
    assert defaults.palette == "deep6"
    assert defaults.figure_width == 7.0
    assert defaults.figure_height == 4.0
    assert defaults.dpi == 300
    assert defaults.show_mean is False


def test_load_defaults_missing_file_raises(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.toml"

    with pytest.raises(FileNotFoundError):
        _ = load_plot_training_times_defaults(missing_path)


@pytest.mark.parametrize(
    ("toml_content", "expected_error"),
    [
        (
            """
            [tool.other]
            enabled = true
            """,
            KeyError,
        ),
        (
            """
            [tool.plot]
            style = "whitegrid"
            context = "notebook"
            palette = "colorblind"
            figure_width = 8.0
            figure_height = 5.0
            dpi = 150
            """,
            KeyError,
        ),
    ],
)
def test_load_defaults_missing_required_table_raises_key_error(
    tmp_path: Path,
    toml_content: str,
    expected_error: type[Exception],
) -> None:
    config_path = _write_toml(tmp_path, toml_content)

    with pytest.raises(expected_error):
        _ = load_plot_training_times_defaults(config_path)


def test_load_defaults_invalid_value_raises(tmp_path: Path) -> None:
    toml_content = """
    [tool.plot]
    style = "whitegrid"
    context = "notebook"
    palette = "colorblind"
    figure_width = 0.0
    figure_height = 5.0
    dpi = 150
    
    [tool.plot.training_times]
    output_path = "output.png"
    title = "Title"
    x_label = "X"
    y_label = "Y"
    show_mean = true
    """
    config_path = _write_toml(tmp_path, toml_content)

    with pytest.raises(ValueError):
        _ = load_plot_training_times_defaults(config_path)


def test_get_args_uses_baseline_without_reading_config(tmp_path: Path) -> None:
    baseline = _make_defaults(
        output_path=Path("from_baseline.png"),
        title="Baseline Title",
        dpi=200,
        show_mean=True,
    )
    nonexistent_config = tmp_path / "missing_pyproject.toml"

    args = get_plot_training_times_args(
        baseline=baseline,
        config_path=nonexistent_config,
        argv=["--input-paths", "runs/a.parquet"],
    )

    assert args == PlotTrainingTimesArgs(
        input_paths=(Path("runs/a.parquet"),),
        labels=("a.parquet",),
        output_path=Path("from_baseline.png"),
        title="Baseline Title",
        x_label="Default X",
        y_label="Default Y",
        figure_width=10.0,
        figure_height=6.0,
        dpi=200,
        style="ticks",
        context="paper",
        palette="deep",
        show_mean=True,
    )


def test_get_args_loads_from_config_when_baseline_is_none(
    tmp_path: Path,
) -> None:
    config_path = _write_toml(tmp_path, _VALID_TOML)

    args = get_plot_training_times_args(
        baseline=None,
        config_path=config_path,
        argv=[
            "--input-paths",
            "directory_1/experiment_1.parquet",
            "directory_2/experiment_2.v_1.parquet",
        ],
    )

    assert args.input_paths == (
        Path("directory_1/experiment_1.parquet"),
        Path("directory_2/experiment_2.v_1.parquet"),
    )
    assert args.labels == ("experiment_1.parquet", "experiment_2.v_1.parquet")
    assert args.output_path == Path("artifacts/training_times.png")
    assert args.title == "Training Times per Generation"
    assert args.dpi == 150
    assert args.show_mean is True


def test_get_args_explicit_labels_matching_inputs() -> None:
    baseline = _make_defaults()

    args = get_plot_training_times_args(
        baseline=baseline,
        argv=[
            "--input-paths",
            "a.parquet",
            "b.parquet",
            "--labels",
            "Run A",
            "Run B",
        ],
    )

    assert args.input_paths == (Path("a.parquet"), Path("b.parquet"))
    assert args.labels == ("Run A", "Run B")


@pytest.mark.parametrize(
    "argv",
    [
        ["--input-paths", "a.parquet", "b.parquet", "--labels", "Only One"],
        ["--input-paths", "a.parquet", "--labels", "One", "Two", "Three"],
    ],
)
def test_get_args_mismatched_label_count_raises_value_error(
    argv: list[str],
) -> None:
    baseline = _make_defaults()

    with pytest.raises(ValueError, match="labels"):
        _ = get_plot_training_times_args(baseline=baseline, argv=argv)


def test_get_args_all_cli_overrides() -> None:
    baseline = _make_defaults(show_mean=False)

    args = get_plot_training_times_args(
        baseline=baseline,
        argv=[
            "--input-paths",
            "one.parquet",
            "--labels",
            "Custom Label",
            "--output-path",
            "custom/output.pdf",
            "--title",
            "Custom Title",
            "--x-label",
            "Custom X",
            "--y-label",
            "Custom Y",
            "--figure-width",
            "12.5",
            "--figure-height",
            "7.25",
            "--dpi",
            "600",
            "--style",
            "WHITE",
            "--context",
            "POSTER",
            "--palette",
            "COLORBLIND",
            "--show-mean",
            "true",
        ],
    )

    assert args == PlotTrainingTimesArgs(
        input_paths=(Path("one.parquet"),),
        labels=("Custom Label",),
        output_path=Path("custom/output.pdf"),
        title="Custom Title",
        x_label="Custom X",
        y_label="Custom Y",
        figure_width=12.5,
        figure_height=7.25,
        dpi=600,
        style="white",
        context="poster",
        palette="colorblind",
        show_mean=True,
    )


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--input-paths", "a.parquet", "--labels"],
        ["--input-paths", "a.parquet", "--dpi", "0"],
    ],
)
def test_get_args_invalid_cli_exits_with_code_2(argv: list[str]) -> None:
    baseline = _make_defaults()

    with pytest.raises(SystemExit) as exception_info:
        _ = get_plot_training_times_args(baseline=baseline, argv=argv)

    assert exception_info.value.code == 2

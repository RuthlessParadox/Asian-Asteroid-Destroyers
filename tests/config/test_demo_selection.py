from pathlib import Path

import pytest

from asian_asteroid_destroyers.config import (
    DemoSelectionArgs,
    DemoSelectionDefaults,
    get_demo_selection_args,
    load_demo_selection_defaults,
)


def _write_toml(
    tmp_path: Path,
    content: str,
    name: str = "config.toml",
) -> Path:
    file_path = tmp_path / name
    _ = file_path.write_text(content, encoding="utf-8")
    return file_path


def test_load_demo_selection_defaults_minimal_and_full(
    tmp_path: Path,
) -> None:
    minimal_config = _write_toml(
        tmp_path,
        """
        [tool.demo]
        scenarios_path = "assets/scenarios/demo_scenarios.json"
        individual_path = "assets/demo_individual.json"

        [tool.demo.selector]
        """,
        name="minimal.toml",
    )
    minimal = load_demo_selection_defaults(minimal_config)
    assert minimal == DemoSelectionDefaults(
        scenarios_path=Path("assets/scenarios/demo_scenarios.json"),
        output_path=Path("assets/demo_individual.json"),
        workers=None,
    )

    full_config = _write_toml(
        tmp_path,
        """
        [tool.demo]
        scenarios_path = "custom/scenarios.json"
        individual_path = "custom/output.json"

        [tool.demo.selector]
        workers = 6
        """,
        name="full.toml",
    )
    loaded = load_demo_selection_defaults(full_config)
    assert loaded == DemoSelectionDefaults(
        scenarios_path=Path("custom/scenarios.json"),
        output_path=Path("custom/output.json"),
        workers=6,
    )


def test_load_demo_selection_defaults_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.toml"
    with pytest.raises(FileNotFoundError):
        _ = load_demo_selection_defaults(missing)


@pytest.mark.parametrize(
    ("toml_body", "expected_exception"),
    [
        ("", KeyError),
        (
            """
            [tool.demo]
            scenarios_path = "scenarios.json"
            individual_path = "output.json"
            """,
            KeyError,
        ),
        (
            """
            [tool.demo]
            scenarios_path = ""
            individual_path = "output.json"

            [tool.demo.selector]
            """,
            TypeError,
        ),
        (
            """
            [tool.demo]
            scenarios_path = "scenarios.json"
            individual_path = 123

            [tool.demo.selector]
            """,
            TypeError,
        ),
        (
            """
            [tool.demo]
            scenarios_path = "scenarios.json"
            individual_path = "output.json"

            [tool.demo.selector]
            workers = 0
            """,
            ValueError,
        ),
        (
            """
            [tool.demo]
            scenarios_path = "scenarios.json"
            individual_path = "output.json"

            [tool.demo.selector]
            workers = true
            """,
            TypeError,
        ),
    ],
)
def test_load_demo_selection_defaults_invalid_config(
    tmp_path: Path,
    toml_body: str,
    expected_exception: type[Exception],
) -> None:
    config = _write_toml(tmp_path, toml_body)
    with pytest.raises(expected_exception):
        _ = load_demo_selection_defaults(config)


def test_get_demo_selection_args_uses_baseline_and_overrides(
    tmp_path: Path,
) -> None:
    baseline = DemoSelectionDefaults(
        scenarios_path=Path("base/scenarios.json"),
        output_path=Path("base/out.json"),
        workers=4,
    )
    unused_cfg = tmp_path / "unused.toml"

    inherited = get_demo_selection_args(
        baseline=baseline,
        config_path=unused_cfg,
        argv=["--history-path", "runs/history.parquet"],
    )
    assert inherited == DemoSelectionArgs(
        history_path=Path("runs/history.parquet"),
        scenarios_path=Path("base/scenarios.json"),
        output_path=Path("base/out.json"),
        workers=4,
    )

    overridden = get_demo_selection_args(
        baseline=baseline,
        config_path=unused_cfg,
        argv=[
            "--history-path",
            "runs/history.parquet",
            "--scenarios-path",
            "override/scenarios.json",
            "--output-path",
            "override/out.json",
            "--workers",
            "12",
        ],
    )
    assert overridden == DemoSelectionArgs(
        history_path=Path("runs/history.parquet"),
        scenarios_path=Path("override/scenarios.json"),
        output_path=Path("override/out.json"),
        workers=12,
    )


def test_get_demo_selection_args_overrides_none_workers(
    tmp_path: Path,
) -> None:
    baseline = DemoSelectionDefaults(
        scenarios_path=Path("base/scenarios.json"),
        output_path=Path("base/output.json"),
    )
    assert baseline.workers is None

    parsed = get_demo_selection_args(
        baseline=baseline,
        config_path=tmp_path / "unused.toml",
        argv=["--history-path", "runs/history.parquet", "--workers", "2"],
    )
    assert parsed.workers == 2


def test_get_demo_selection_args_loads_from_explicit_config_path(
    tmp_path: Path,
) -> None:
    config = _write_toml(
        tmp_path,
        """
        [tool.demo]
        scenarios_path = "config/scenarios.json"
        individual_path = "config/output.json"

        [tool.demo.selector]
        workers = 3
        """,
    )
    parsed = get_demo_selection_args(
        baseline=None,
        config_path=config,
        argv=["--history-path", "config/history.parquet"],
    )
    assert parsed == DemoSelectionArgs(
        history_path=Path("config/history.parquet"),
        scenarios_path=Path("config/scenarios.json"),
        output_path=Path("config/output.json"),
        workers=3,
    )


def test_get_demo_selection_args_missing_config_path_raises(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        _ = get_demo_selection_args(
            baseline=None,
            config_path=tmp_path / "missing.toml",
            argv=["--history-path", "config/history.parquet"],
        )


def test_get_demo_selection_args_paths_with_spaces(tmp_path: Path) -> None:
    baseline = DemoSelectionDefaults(
        scenarios_path=Path("directory with spaces/scenarios.json"),
        output_path=Path("directory with spaces/output.json"),
    )
    parsed = get_demo_selection_args(
        baseline=baseline,
        argv=["--history-path", str(tmp_path / "my run/history.parquet")],
    )
    assert parsed == DemoSelectionArgs(
        history_path=tmp_path / "my run/history.parquet",
        scenarios_path=Path("directory with spaces/scenarios.json"),
        output_path=Path("directory with spaces/output.json"),
        workers=None,
    )


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--history-path", "history.parquet", "--workers", "0"],
        ["--history-path", "history.parquet", "--workers", "abc"],
    ],
)
def test_get_demo_selection_args_cli_errors_exit(argv: list[str]) -> None:
    baseline = DemoSelectionDefaults(
        scenarios_path=Path("scenarios.json"),
        output_path=Path("output.json"),
    )
    with pytest.raises(SystemExit) as exception_info:
        _ = get_demo_selection_args(baseline=baseline, argv=argv)
    assert exception_info.value.code == 2


def test_get_demo_selection_args_help_exits_zero() -> None:
    baseline = DemoSelectionDefaults(
        scenarios_path=Path("scenarios.json"),
        output_path=Path("output.json"),
    )
    with pytest.raises(SystemExit) as exception_info:
        _ = get_demo_selection_args(baseline=baseline, argv=["--help"])
    assert exception_info.value.code == 0

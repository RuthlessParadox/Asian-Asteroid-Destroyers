from pathlib import Path

import pytest

from asian_asteroid_destroyers.config import (
    DemoPlaybackArgs,
    DemoPlaybackDefaults,
    get_demo_playback_args,
    load_demo_playback_defaults,
)


def _write_toml(
    tmp_path: Path,
    content: str,
    filename: str = "config.toml",
) -> Path:
    file_path = tmp_path / filename
    _ = file_path.write_text(content, encoding="utf-8")
    return file_path


def _sample_defaults(
    *,
    individual_path: str = "baseline/individual.json",
    scenarios_path: str = "baseline/scenarios.json",
    controller_name: str = "baseline_controller",
    realtime_multiplier: float | None = 1.5,
    frame_skip: int | None = 2,
) -> DemoPlaybackDefaults:
    return DemoPlaybackDefaults(
        individual_path=Path(individual_path),
        scenarios_path=Path(scenarios_path),
        controller_name=controller_name,
        realtime_multiplier=realtime_multiplier,
        frame_skip=frame_skip,
    )


def test_load_defaults_required_fields_only(tmp_path: Path) -> None:
    toml_path = _write_toml(
        tmp_path,
        """
        [tool.demo]
        individual_path = "artifacts/best.json"
        scenarios_path = "scenarios/deterministic.json"

        [tool.demo.playback]
        controller_name = "greedy_bot"
        """,
    )

    defaults = load_demo_playback_defaults(toml_path)

    assert defaults == DemoPlaybackDefaults(
        individual_path=Path("artifacts/best.json"),
        scenarios_path=Path("scenarios/deterministic.json"),
        controller_name="greedy_bot",
        realtime_multiplier=None,
        frame_skip=None,
    )
    assert isinstance(defaults.individual_path, Path)
    assert isinstance(defaults.scenarios_path, Path)


def test_load_defaults_all_fields_and_str_path(tmp_path: Path) -> None:
    toml_path = _write_toml(
        tmp_path,
        """
        [tool.demo]
        individual_path = "models/champion.json"
        scenarios_path = "suites/smoke.json"

        [tool.demo.playback]
        controller_name = "neural_pilot"
        realtime_multiplier = 2
        frame_skip = 4
        """,
    )

    defaults = load_demo_playback_defaults(str(toml_path))

    assert defaults == DemoPlaybackDefaults(
        individual_path=Path("models/champion.json"),
        scenarios_path=Path("suites/smoke.json"),
        controller_name="neural_pilot",
        realtime_multiplier=2.0,
        frame_skip=4,
    )
    assert isinstance(defaults.realtime_multiplier, float)


@pytest.mark.parametrize(
    ("toml_content", "expected_error"),
    [
        (
            "[tool.demo]\nindividual_path = 'a.json'\n"
            + "scenarios_path = 'b.json'\n",
            KeyError,
        ),
        (
            """
            [tool.demo]
            individual_path = ""
            scenarios_path = "b.json"

            [tool.demo.playback]
            controller_name = "bot"
            """,
            TypeError,
        ),
        (
            """
            [tool.demo]
            individual_path = "a.json"
            scenarios_path = "b.json"

            [tool.demo.playback]
            controller_name = ""
            """,
            TypeError,
        ),
        (
            """
            [tool.demo]
            individual_path = "a.json"
            scenarios_path = "b.json"

            [tool.demo.playback]
            controller_name = "bot"
            realtime_multiplier = -0.5
            """,
            ValueError,
        ),
        (
            """
            [tool.demo]
            individual_path = "a.json"
            scenarios_path = "b.json"

            [tool.demo.playback]
            controller_name = "bot"
            realtime_multiplier = true
            """,
            TypeError,
        ),
        (
            """
            [tool.demo]
            individual_path = "a.json"
            scenarios_path = "b.json"

            [tool.demo.playback]
            controller_name = "bot"
            frame_skip = 0
            """,
            ValueError,
        ),
        (
            """
            [tool.demo]
            individual_path = "a.json"
            scenarios_path = "b.json"

            [tool.demo.playback]
            controller_name = "bot"
            frame_skip = false
            """,
            TypeError,
        ),
    ],
)
def test_load_defaults_invalid_structure_or_values(
    tmp_path: Path,
    toml_content: str,
    expected_error: type[Exception],
) -> None:
    toml_path = _write_toml(tmp_path, toml_content)

    with pytest.raises(expected_error):
        _ = load_demo_playback_defaults(toml_path)


def test_load_defaults_missing_file_raises(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.toml"

    with pytest.raises(FileNotFoundError):
        _ = load_demo_playback_defaults(missing_path)


def test_get_args_uses_baseline_without_loading_config(tmp_path: Path) -> None:
    baseline = _sample_defaults()
    non_existent_config = tmp_path / "missing.toml"

    args = get_demo_playback_args(
        baseline=baseline,
        config_path=non_existent_config,
        argv=[],
    )

    assert args == DemoPlaybackArgs(
        individual_path=baseline.individual_path,
        scenarios_path=baseline.scenarios_path,
        controller_name=baseline.controller_name,
        realtime_multiplier=baseline.realtime_multiplier,
        frame_skip=baseline.frame_skip,
    )


def test_get_args_loads_config_when_baseline_is_none(tmp_path: Path) -> None:
    toml_path = _write_toml(
        tmp_path,
        """
        [tool.demo]
        individual_path = "config/individual.json"
        scenarios_path = "config/scenarios.json"

        [tool.demo.playback]
        controller_name = "config_bot"
        realtime_multiplier = 0.5
        frame_skip = 3
        """,
    )

    args = get_demo_playback_args(
        baseline=None,
        config_path=toml_path,
        argv=["--controller-name", "cli_override_bot"],
    )

    assert args == DemoPlaybackArgs(
        individual_path=Path("config/individual.json"),
        scenarios_path=Path("config/scenarios.json"),
        controller_name="cli_override_bot",
        realtime_multiplier=0.5,
        frame_skip=3,
    )


def test_get_args_overrides_all_fields_including_zero_multiplier() -> None:
    baseline = _sample_defaults(realtime_multiplier=3.0, frame_skip=5)

    args = get_demo_playback_args(
        baseline=baseline,
        argv=[
            "--individual-path",
            "override/individual.json",
            "--scenarios-path",
            "override/scenarios.json",
            "--controller-name",
            "turbo_bot",
            "--realtime-multiplier",
            "0",
            "--frame-skip",
            "1",
        ],
    )

    assert args == DemoPlaybackArgs(
        individual_path=Path("override/individual.json"),
        scenarios_path=Path("override/scenarios.json"),
        controller_name="turbo_bot",
        realtime_multiplier=0.0,
        frame_skip=1,
    )


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["--realtime-multiplier", "-0.1"],
        ["--realtime-multiplier", "not-a-float"],
        ["--frame-skip", "0"],
        ["--frame-skip", "-2"],
        ["--frame-skip", "1.5"],
        ["--frame-skip", "not-an-int"],
        ["--unknown-flag"],
    ],
)
def test_get_args_rejects_invalid_cli_arguments(bad_argv: list[str]) -> None:
    baseline = _sample_defaults()

    with pytest.raises(SystemExit) as exc_info:
        _ = get_demo_playback_args(baseline=baseline, argv=bad_argv)

    assert exc_info.value.code != 0

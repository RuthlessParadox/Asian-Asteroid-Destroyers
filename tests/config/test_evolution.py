from pathlib import Path

import pytest

from asian_asteroid_destroyers.config import (
    EvolutionArgs,
    EvolutionDefaults,
    get_evolution_args,
    load_evolution_defaults,
)

_MINIMAL_EVOLUTION_TOML = """
[tool.evolution]
generations = 50
population_size = 100
save_interval = 10
re_evaluate_interval = 5
cx_pb = 0.8
mut_pb = 0.2
scenarios_path = "scenarios/suite.json"
"""

_FULL_EVOLUTION_TOML = """
[tool.evolution]
generations = 120
population_size = 200
save_interval = 25
re_evaluate_interval = 10
cx_pb = 0.9
mut_pb = 0.15
scenarios_path = "configs/dense_asteroids.json"
workers = 8
master_seed = 42
"""


def _write_toml(
    tmp_path: Path,
    content: str,
    filename: str = "pyproject.toml",
) -> Path:
    toml_file = tmp_path / filename
    _ = toml_file.write_text(content.strip() + "\n", encoding="utf-8")
    return toml_file


def _sample_baseline(tmp_path: Path) -> EvolutionDefaults:
    return EvolutionDefaults(
        generations=40,
        population_size=80,
        save_interval=8,
        re_evaluate_interval=4,
        cx_pb=0.75,
        mut_pb=0.25,
        scenarios_path=tmp_path / "baseline_scenarios.json",
        workers=4,
        master_seed=123,
    )


def test_load_evolution_defaults_minimal_table(tmp_path: Path) -> None:
    config_path = _write_toml(tmp_path, _MINIMAL_EVOLUTION_TOML)

    defaults = load_evolution_defaults(config_path)

    assert defaults == EvolutionDefaults(
        generations=50,
        population_size=100,
        save_interval=10,
        re_evaluate_interval=5,
        cx_pb=0.8,
        mut_pb=0.2,
        scenarios_path=Path("scenarios/suite.json"),
        workers=None,
        master_seed=None,
    )


def test_load_evolution_defaults_full_table_with_str_path(
    tmp_path: Path,
) -> None:
    config_path = _write_toml(tmp_path, _FULL_EVOLUTION_TOML)

    defaults = load_evolution_defaults(str(config_path))

    assert defaults == EvolutionDefaults(
        generations=120,
        population_size=200,
        save_interval=25,
        re_evaluate_interval=10,
        cx_pb=0.9,
        mut_pb=0.15,
        scenarios_path=Path("configs/dense_asteroids.json"),
        workers=8,
        master_seed=42,
    )


def test_load_evolution_defaults_boundary_values(tmp_path: Path) -> None:
    content = """
    [tool.evolution]
    generations = 1
    population_size = 1
    save_interval = 1
    re_evaluate_interval = 1
    cx_pb = 0.0
    mut_pb = 1.0
    scenarios_path = "scenario.json"
    workers = 1
    master_seed = 0
    """
    config_path = _write_toml(tmp_path, content)

    defaults = load_evolution_defaults(config_path)

    assert defaults.cx_pb == pytest.approx(0.0)
    assert defaults.mut_pb == pytest.approx(1.0)
    assert defaults.workers == 1
    assert defaults.master_seed == 0


def test_load_evolution_defaults_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _ = load_evolution_defaults(tmp_path / "does_not_exist.toml")


def test_load_evolution_defaults_missing_table_raises(tmp_path: Path) -> None:
    config_path = _write_toml(tmp_path, "[tool.other]\nfoo = 1\n")

    with pytest.raises(KeyError):
        _ = load_evolution_defaults(config_path)


@pytest.mark.parametrize(
    ("field_override", "expected_error"),
    [
        ("generations = 0", ValueError),
        ("cx_pb = 1.1", ValueError),
        ('scenarios_path = ""', TypeError),
        ("master_seed = -1", ValueError),
    ],
)
def test_load_evolution_defaults_invalid_values_raise(
    tmp_path: Path,
    field_override: str,
    expected_error: type[Exception],
) -> None:
    base_lines = {
        "generations": "generations = 10",
        "population_size": "population_size = 20",
        "save_interval": "save_interval = 5",
        "re_evaluate_interval": "re_evaluate_interval = 2",
        "cx_pb": "cx_pb = 0.8",
        "mut_pb": "mut_pb = 0.2",
        "scenarios_path": 'scenarios_path = "suite.json"',
    }
    key = field_override.split("=", maxsplit=1)[0].strip()
    base_lines[key] = field_override

    content = "[tool.evolution]\n" + "\n".join(base_lines.values())
    config_path = _write_toml(tmp_path, content)

    with pytest.raises(expected_error):
        _ = load_evolution_defaults(config_path)


def test_get_evolution_args_uses_baseline_without_reading_config(
    tmp_path: Path,
) -> None:
    baseline = _sample_baseline(tmp_path)

    args = get_evolution_args(
        baseline=baseline,
        config_path=tmp_path / "ignored_missing.toml",
        argv=[],
    )

    assert args == EvolutionArgs(
        generations=baseline.generations,
        population_size=baseline.population_size,
        save_interval=baseline.save_interval,
        re_evaluate_interval=baseline.re_evaluate_interval,
        cx_pb=baseline.cx_pb,
        mut_pb=baseline.mut_pb,
        scenarios_path=baseline.scenarios_path,
        workers=baseline.workers,
        master_seed=baseline.master_seed,
        resume_from=None,
    )


def test_get_evolution_args_loads_config_when_baseline_is_none(
    tmp_path: Path,
) -> None:
    config_path = _write_toml(tmp_path, _FULL_EVOLUTION_TOML)

    args = get_evolution_args(
        baseline=None,
        config_path=config_path,
        argv=[],
    )

    assert args == EvolutionArgs(
        generations=120,
        population_size=200,
        save_interval=25,
        re_evaluate_interval=10,
        cx_pb=0.9,
        mut_pb=0.15,
        scenarios_path=Path("configs/dense_asteroids.json"),
        workers=8,
        master_seed=42,
        resume_from=None,
    )


def test_get_evolution_args_overrides_cli_flags(tmp_path: Path) -> None:
    baseline = _sample_baseline(tmp_path)
    new_scenarios = tmp_path / "override_scenarios.json"
    checkpoint_file = tmp_path / "checkpoint.pkl"

    args = get_evolution_args(
        baseline=baseline,
        argv=[
            "--generations",
            "300",
            "--population-size",
            "64",
            "--save-interval",
            "15",
            "--re-evaluate-interval",
            "3",
            "--cx-pb",
            "0.0",
            "--mut-pb",
            "1.0",
            "--scenarios-path",
            str(new_scenarios),
            "--workers",
            "1",
            "--master-seed",
            "0",
            "--resume-from",
            str(checkpoint_file),
        ],
    )

    assert args == EvolutionArgs(
        generations=300,
        population_size=64,
        save_interval=15,
        re_evaluate_interval=3,
        cx_pb=0.0,
        mut_pb=1.0,
        scenarios_path=new_scenarios,
        workers=1,
        master_seed=0,
        resume_from=checkpoint_file,
    )


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["--generations", "0"],
        ["--cx-pb", "1.1"],
        ["--master-seed", "-1"],
        ["--resume-from", ""],
        ["--unknown-flag"],
    ],
)
def test_get_evolution_args_invalid_cli_exits_with_code_two(
    tmp_path: Path,
    bad_argv: list[str],
) -> None:
    baseline = _sample_baseline(tmp_path)

    with pytest.raises(SystemExit) as exception_info:
        _ = get_evolution_args(baseline=baseline, argv=bad_argv)

    assert exception_info.value.code == 2

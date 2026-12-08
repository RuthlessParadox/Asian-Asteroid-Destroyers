from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .parsers import (
    parse_non_negative_int,
    parse_positive_int,
    parse_probability,
)
from .toml_tables import load_tool_table
from .toml_values import (
    optional_int,
    require_non_empty_str,
    require_positive_int,
    require_probability,
)

if TYPE_CHECKING:
    import os


@dataclass(frozen=True)
class EvolutionDefaults:
    generations: int
    population_size: int
    save_interval: int
    re_evaluate_interval: int
    cx_pb: float
    mut_pb: float
    scenarios_path: Path
    workers: int | None = None
    master_seed: int | None = None
    checkpoint_interval: int | None = None


@dataclass(frozen=True)
class EvolutionArgs:
    generations: int
    population_size: int
    save_interval: int
    re_evaluate_interval: int
    cx_pb: float
    mut_pb: float
    scenarios_path: Path
    workers: int | None = None
    master_seed: int | None = None
    checkpoint_interval: int | None = None
    resume_from: Path | None = None


def load_evolution_defaults(
    config_path: str | os.PathLike[str] = "pyproject.toml",
) -> EvolutionDefaults:
    table_label = "tool.evolution"
    evolution_table = load_tool_table(config_path, ("evolution",))

    generations = require_positive_int(
        evolution_table,
        "generations",
        table_label,
    )
    population_size = require_positive_int(
        evolution_table,
        "population_size",
        table_label,
    )
    save_interval = require_positive_int(
        evolution_table,
        "save_interval",
        table_label,
    )
    re_evaluate_interval = require_positive_int(
        evolution_table,
        "re_evaluate_interval",
        table_label,
    )
    cx_pb = require_probability(evolution_table, "cx_pb", table_label)
    mut_pb = require_probability(evolution_table, "mut_pb", table_label)
    scenarios_path = require_non_empty_str(
        evolution_table,
        "scenarios_path",
        table_label,
    )

    workers = optional_int(evolution_table, "workers", table_label)
    master_seed = optional_int(evolution_table, "master_seed", table_label)
    checkpoint_interval = optional_int(
        evolution_table,
        "checkpoint_interval",
        table_label,
    )

    return EvolutionDefaults(
        generations=generations,
        population_size=population_size,
        save_interval=save_interval,
        re_evaluate_interval=re_evaluate_interval,
        cx_pb=cx_pb,
        mut_pb=mut_pb,
        scenarios_path=Path(scenarios_path),
        workers=workers,
        master_seed=master_seed,
        checkpoint_interval=checkpoint_interval,
    )


def _build_parser(defaults: EvolutionDefaults) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run NSGA-III evolutionary training for fuzzy controllers."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    _ = parser.add_argument(
        "--generations",
        type=parse_positive_int,
        default=defaults.generations,
        help="Number of evolutionary generations to run",
    )
    _ = parser.add_argument(
        "--population-size",
        type=parse_positive_int,
        default=defaults.population_size,
        help="Population size per generation",
    )
    _ = parser.add_argument(
        "--save-interval",
        type=parse_positive_int,
        default=defaults.save_interval,
        help="Generation interval for logging history snapshots",
    )
    _ = parser.add_argument(
        "--re-evaluate-interval",
        type=parse_positive_int,
        default=defaults.re_evaluate_interval,
        help="Generation interval for re-evaluating individuals",
    )
    _ = parser.add_argument(
        "--cx-pb",
        type=parse_probability,
        default=defaults.cx_pb,
        help="Crossover probability in [0.0, 1.0]",
    )
    _ = parser.add_argument(
        "--mut-pb",
        type=parse_probability,
        default=defaults.mut_pb,
        help="Mutation probability in [0.0, 1.0]",
    )
    _ = parser.add_argument(
        "--scenarios-path",
        type=str,
        default=str(defaults.scenarios_path),
        help="Path to scenario suite JSON file",
    )
    _ = parser.add_argument(
        "--workers",
        type=parse_positive_int,
        default=defaults.workers,
        help="Number of worker processes for evaluation",
    )
    _ = parser.add_argument(
        "--master-seed",
        type=parse_non_negative_int,
        default=defaults.master_seed,
        help="Explicit master seed for deterministic runs",
    )
    _ = parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Optional path to a checkpoint file to resume training from",
    )
    _ = parser.add_argument(
        "--checkpoint-interval",
        type=parse_positive_int,
        default=defaults.checkpoint_interval,
        help="Generation interval for saving checkpoints",
    )
    return parser


def get_evolution_args(
    baseline: EvolutionDefaults | None = None,
    config_path: str | os.PathLike[str] = "pyproject.toml",
) -> EvolutionArgs:
    resolved_defaults = (
        baseline
        if baseline is not None
        else load_evolution_defaults(config_path)
    )
    parser = _build_parser(resolved_defaults)
    namespace = parser.parse_args()

    generations: int = namespace.generations  # pyright: ignore[reportAny]
    population_size: int = (  # pyright: ignore[reportAny]
        namespace.population_size
    )
    save_interval: int = namespace.save_interval  # pyright: ignore[reportAny]
    re_evaluate_interval: int = (  # pyright: ignore[reportAny]
        namespace.re_evaluate_interval
    )
    cx_pb: float = namespace.cx_pb  # pyright: ignore[reportAny]
    mut_pb: float = namespace.mut_pb  # pyright: ignore[reportAny]
    scenarios_path_str: str = (  # pyright: ignore[reportAny]
        namespace.scenarios_path
    )
    workers: int | None = namespace.workers  # pyright: ignore[reportAny]
    master_seed: int | None = (  # pyright: ignore[reportAny]
        namespace.master_seed
    )
    checkpoint_interval: int | None = (  # pyright: ignore[reportAny]
        namespace.checkpoint_interval
    )
    resume_from_str: str | None = (  # pyright: ignore[reportAny]
        namespace.resume_from
    )

    return EvolutionArgs(
        generations=generations,
        population_size=population_size,
        save_interval=save_interval,
        re_evaluate_interval=re_evaluate_interval,
        cx_pb=cx_pb,
        mut_pb=mut_pb,
        scenarios_path=Path(scenarios_path_str),
        workers=workers,
        master_seed=master_seed,
        checkpoint_interval=checkpoint_interval,
        resume_from=Path(resume_from_str) if resume_from_str else None,
    )

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .base import load_evolution_config
from .parsers import (
    parse_non_negative_float,
    parse_non_negative_int,
    parse_positive_int,
)

if TYPE_CHECKING:
    import os

    from .base import EvolutionConfig


@dataclass(frozen=True)
class TrainerArgs:
    generations: int
    population_size: int
    save_interval: int
    cx_pb: float
    mut_pb: float
    scenarios_path: Path
    resume: Path | None = None
    seed: int | None = None
    workers: int | None = None
    re_evaluate_interval: int | None = None


def get_trainer_config(
    baseline: EvolutionConfig | None = None,
    config_path: str | os.PathLike[str] = "pyproject.toml",
) -> TrainerArgs:
    if baseline is None:
        baseline = load_evolution_config(config_path)

    parser = argparse.ArgumentParser(
        description="Run evolutionary training with layered hyperparameters.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    _ = parser.add_argument(
        "--generations",
        type=parse_positive_int,
        default=baseline.generations,
        help="Number of evolutionary generations to simulate",
    )
    _ = parser.add_argument(
        "--population-size",
        type=parse_positive_int,
        default=baseline.population_size,
        help="Size of the individual population",
    )
    _ = parser.add_argument(
        "--save-interval",
        type=parse_positive_int,
        default=baseline.save_interval,
        help="Generation frequency for periodic checkpoints",
    )
    _ = parser.add_argument(
        "--cx-pb",
        type=parse_non_negative_float,
        default=baseline.cx_pb,
        help="Crossover probability coefficient",
    )
    _ = parser.add_argument(
        "--mut-pb",
        type=parse_non_negative_float,
        default=baseline.mut_pb,
        help="Mutation probability coefficient",
    )
    _ = parser.add_argument(
        "--scenarios-path",
        type=str,
        default=str(baseline.scenarios_path),
        help="Path to JSON containing training scenarios",
    )
    _ = parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to an experiment directory to resume training from",
    )
    _ = parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Master seed to use for random number generation",
    )
    _ = parser.add_argument(
        "--workers",
        type=parse_non_negative_int,
        default=None,
        help="Number of workers to use during multiprocessing",
    )
    _ = parser.add_argument(
        "--re-evaluate-interval",
        type=parse_non_negative_int,
        default=None,
        help="Generation frequency for full survivor re-evaluation",
    )

    namespace = parser.parse_args()

    generations: int = namespace.generations  # pyright: ignore[reportAny]
    population_size: int = (  # pyright: ignore[reportAny]
        namespace.population_size
    )
    save_interval: int = namespace.save_interval  # pyright: ignore[reportAny]
    cx_pb: float = namespace.cx_pb  # pyright: ignore[reportAny]
    mut_pb: float = namespace.mut_pb  # pyright: ignore[reportAny]
    scenarios_path: str = (  # pyright: ignore[reportAny]
        namespace.scenarios_path
    )
    resume_str: str | None = namespace.resume  # pyright: ignore[reportAny]
    resume = Path(resume_str) if resume_str is not None else None
    seed: int | None = namespace.seed  # pyright: ignore[reportAny]
    workers: int | None = namespace.workers  # pyright: ignore[reportAny]
    re_evaluate_interval: int | None = (  # pyright: ignore[reportAny]
        namespace.re_evaluate_interval
    )

    if resume is not None:
        forbidden_resume_flags = {
            "--population-size",
            "--cx-pb",
            "--mut-pb",
            "--seed",
        }
        conflicting_flags = forbidden_resume_flags.intersection(sys.argv)
        if conflicting_flags:
            flag_str = ", ".join(conflicting_flags)
            raise ValueError(
                "Configuration Conflict: The following flags cannot be "
                + f"changed when resuming an existing run: [{flag_str}]. "
                + "To alter hyperparameters, you must initiate a fresh "
                + "training run."
            )

    return TrainerArgs(
        generations=generations,
        population_size=population_size,
        save_interval=save_interval,
        cx_pb=cx_pb,
        mut_pb=mut_pb,
        scenarios_path=Path(scenarios_path),
        resume=resume,
        seed=seed,
        workers=workers,
        re_evaluate_interval=re_evaluate_interval,
    )

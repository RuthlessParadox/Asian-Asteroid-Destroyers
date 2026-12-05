from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import polars as pl
from kesslergame import KesslerGame
from kesslergame.graphics import GraphicsType

from asian_asteroid_destroyers.chromosomes import (
    get_default_controller_template,
    hydrate_chromosome_blueprint,
)
from asian_asteroid_destroyers.config import get_demo_config
from asian_asteroid_destroyers.controllers import FuzzyController
from asian_asteroid_destroyers.game_settings import DEFAULT_GAME_SETTINGS
from asian_asteroid_destroyers.scenarios import load_scenario_suite

if TYPE_CHECKING:
    from pathlib import Path

    from kesslergame.settings_dicts import SettingsDict

    from asian_asteroid_destroyers.chromosomes import (
        ControllerChromosome,
        FlatGenome,
    )
    from asian_asteroid_destroyers.config import DemoArgs
    from asian_asteroid_destroyers.game_settings import KesslerGameSettings
    from asian_asteroid_destroyers.scenarios import RootJsonSchema


class _CandidateSnapshot(TypedDict):
    rank: int
    fitness: list[float]
    genome: FlatGenome


@dataclass(frozen=True)
class _ParsedFitness:
    asteroid_fraction: float
    accuracy: float
    survival_fraction: float
    deaths: float


def _parse_fitness(values: list[float]) -> _ParsedFitness:
    expected_len = 4
    if len(values) != expected_len:
        raise ValueError(
            f"Expected {expected_len} fitness objectives "
            + "[asteroid_fraction, accuracy, survival_fraction, deaths], "
            + f"got {len(values)}."
        )
    return _ParsedFitness(
        asteroid_fraction=float(values[0]),
        accuracy=float(values[1]),
        survival_fraction=float(values[2]),
        deaths=float(values[3]),
    )


def _safety_score(deaths: float) -> float:
    clamped_deaths = max(deaths, 0.0)
    return 1.0 / (1.0 + clamped_deaths)


def _engagement_score(fitness: _ParsedFitness) -> float:
    safety = _safety_score(fitness.deaths)
    return (
        0.45 * fitness.asteroid_fraction
        + 0.25 * fitness.accuracy
        + 0.20 * safety
        + 0.10 * fitness.survival_fraction
    )


def _is_better_candidate(
    candidate: _ParsedFitness,
    current_best: _ParsedFitness,
) -> bool:
    candidate_score = _engagement_score(candidate)
    best_score = _engagement_score(current_best)
    if candidate_score != best_score:
        return candidate_score > best_score
    if candidate.asteroid_fraction != current_best.asteroid_fraction:
        return candidate.asteroid_fraction > current_best.asteroid_fraction
    if candidate.accuracy != current_best.accuracy:
        return candidate.accuracy > current_best.accuracy
    return candidate.deaths < current_best.deaths


def _select_best_genome_from_history(
    history_path: Path,
    target_generation: int | None,
) -> FlatGenome:
    if not history_path.is_file():
        raise FileNotFoundError(
            f"History parquet file not found: {history_path}"
        )

    history = pl.read_parquet(
        history_path,  # type: ignore[arg-type]
    )
    if history.is_empty():
        raise ValueError(
            f"History parquet file contains no rows: {history_path}"
        )

    required_columns = {"generation", "hall_of_fame"}
    missing_columns = required_columns.difference(history.columns)
    if missing_columns:
        missing_str = ", ".join(sorted(missing_columns))
        raise ValueError(
            "History parquet file is missing required columns "
            + f"[{missing_str}]: {history_path}"
        )

    resolved_generation: int
    if target_generation is None:
        latest_generation: int | None = (  # pyright: ignore[reportAssignmentType]
            history["generation"].max()
        )
        if latest_generation is None:
            raise ValueError(
                f"Unable to determine latest generation from: {history_path}"
            )
        resolved_generation = latest_generation
    else:
        resolved_generation = target_generation

    generation_rows = history.filter(
        pl.col("generation") == resolved_generation
    )
    if generation_rows.is_empty():
        raise ValueError(
            f"Generation {resolved_generation} not found in: {history_path}"
        )

    raw_snapshots: (  # pyright: ignore[reportAny]
        list[_CandidateSnapshot] | None
    ) = generation_rows["hall_of_fame"][0]
    if raw_snapshots is None:
        raise ValueError(
            f"Generation {resolved_generation} has an empty hall_of_fame list."
        )

    best_genome: FlatGenome | None = None
    best_fitness: _ParsedFitness | None = None

    for snapshot in raw_snapshots:
        fitness = _parse_fitness(snapshot["fitness"])
        genome = snapshot["genome"]
        if not genome:
            continue

        if best_fitness is None or _is_better_candidate(fitness, best_fitness):
            best_fitness = fitness
            best_genome = list(genome)

    if best_genome is None:
        raise ValueError(
            "No valid candidate genome found in generation "
            + f"{resolved_generation}."
        )

    return best_genome


def _load_scenario_json(scenarios_path: Path) -> RootJsonSchema:
    if not scenarios_path.is_file():
        raise FileNotFoundError(
            f"Scenario JSON file not found: {scenarios_path}"
        )
    with open(scenarios_path, "r", encoding="utf-8") as file:
        return json.load(file)  # pyright: ignore[reportAny]


def _build_game_settings(args: DemoArgs) -> SettingsDict:
    settings: SettingsDict = {
        "graphics_type": GraphicsType.Tkinter,
        "prints_on": False,
    }
    if args.realtime_multiplier is not None:
        settings["realtime_multiplier"] = args.realtime_multiplier
    if args.frame_skip is not None:
        settings["frame_skip"] = args.frame_skip
    return settings


def run_demo(
    args: DemoArgs,
    template: ControllerChromosome | None = None,
    game_settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
) -> None:
    resolved_template = (
        template if template is not None else get_default_controller_template()
    )
    best_genome = _select_best_genome_from_history(
        history_path=args.history_path,
        target_generation=args.generation,
    )
    chromosome = hydrate_chromosome_blueprint(best_genome, resolved_template)

    scenario_json = _load_scenario_json(args.scenarios_path)
    scenarios = load_scenario_suite(
        {
            "json_data": scenario_json,
            "seed": None,
            "is_deterministic": True,
        }
    )
    if not scenarios:
        raise ValueError(
            f"Scenario suite contains no scenarios: {args.scenarios_path}"
        )

    game = KesslerGame(settings=_build_game_settings(args))

    for scenario in scenarios:
        controller = FuzzyController(
            chromosome=chromosome,
            name=args.controller_name,
            settings=game_settings,
        )
        _ = game.run(scenario=scenario, controllers=[controller])


def main() -> None:
    args = get_demo_config()
    run_demo(args)


if __name__ == "__main__":
    main()

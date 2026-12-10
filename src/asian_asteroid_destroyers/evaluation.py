from __future__ import annotations

from typing import TYPE_CHECKING, Final

from kesslergame import TrainerEnvironment

from asian_asteroid_destroyers.chromosomes import hydrate_chromosome_blueprint
from asian_asteroid_destroyers.controllers import FuzzyController
from asian_asteroid_destroyers.game_settings import DEFAULT_GAME_SETTINGS
from asian_asteroid_destroyers.scenarios import (
    ScenarioConfig,
    build_scenario_suite,
    load_scenario_suite_schema,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

    from asian_asteroid_destroyers.chromosomes import ControllerChromosome
    from asian_asteroid_destroyers.evokit import Individual
    from asian_asteroid_destroyers.game_settings import KesslerGameSettings
    from asian_asteroid_destroyers.scenarios import ScenarioSuiteSchema

__all__ = ["FuzzyFitnessEvaluator"]


class FuzzyFitnessEvaluator:
    __slots__: tuple[str, ...] = (
        "_template",
        "_scenario_suite_schema",
        "_environment",
        "_settings",
    )
    _template: Final[ControllerChromosome]
    _scenario_suite_schema: Final[ScenarioSuiteSchema]
    _environment: Final[TrainerEnvironment]
    _settings: Final[KesslerGameSettings]

    def __init__(
        self,
        template: ControllerChromosome,
        profile_path: str | os.PathLike[str],
        settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
    ) -> None:
        self._template = template
        self._scenario_suite_schema = load_scenario_suite_schema(
            profile_path,
        )
        self._environment = TrainerEnvironment()
        self._settings = settings

    def evaluate_individual(
        self,
        individual: Individual,
        evaluation_seed: int | Sequence[int],
    ) -> tuple[float, ...]:
        chromosome = hydrate_chromosome_blueprint(
            individual[:],
            self._template,
        )

        seeds: tuple[int, ...] = (
            (evaluation_seed,)
            if isinstance(evaluation_seed, int)
            else tuple(evaluation_seed)
        )
        if not seeds:
            raise ValueError("Evaluation seed sequence cannot be empty.")

        sum_asteroid_fraction = 0.0
        sum_accuracy = 0.0
        sum_survival_fraction = 0.0
        sum_deaths = 0.0
        total_runs = 0

        run_simulation = self._environment.run

        for seed_value in seeds:
            scenarios_pool = build_scenario_suite(
                ScenarioConfig(
                    schema=self._scenario_suite_schema,
                    seed=seed_value,
                    is_deterministic=False,
                ),
            )
            scenario_count = len(scenarios_pool)
            if scenario_count == 0:
                raise ValueError("Scenario suite cannot be empty.")

            for scenario in scenarios_pool:
                controller = FuzzyController(
                    chromosome,
                    settings=self._settings,
                )
                total_runs += 1

                try:
                    score_object, _ = run_simulation(
                        scenario=scenario,
                        controllers=[controller],
                    )

                    time_limit = (
                        scenario.time_limit
                        if scenario.time_limit > 0.0
                        else 1.0
                    )
                    sum_survival_fraction += score_object.sim_time / time_limit

                    for team in score_object.teams:
                        sum_asteroid_fraction += (
                            team.fraction_total_asteroids_hit
                        )
                        sum_accuracy += team.accuracy
                        sum_deaths += team.deaths
                except AssertionError:
                    sum_deaths += 10.0
                    continue

        return (
            sum_asteroid_fraction / total_runs,
            sum_accuracy / total_runs,
            sum_survival_fraction / total_runs,
            sum_deaths / total_runs,
        )

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, cast

from kesslergame import KesslerGame
from kesslergame.graphics import GraphicsType

from asian_asteroid_destroyers.chromosomes import (
    get_default_controller_template,
    hydrate_chromosome_blueprint,
)
from asian_asteroid_destroyers.config import get_demo_playback_args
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
    from asian_asteroid_destroyers.config import DemoPlaybackArgs
    from asian_asteroid_destroyers.game_settings import KesslerGameSettings
    from asian_asteroid_destroyers.scenarios import (
        RootJsonSchema,
        ScenarioConfig,
    )


def _load_genome(individual_path: Path) -> FlatGenome:
    if not individual_path.is_file():
        raise FileNotFoundError(
            f"Demo individual artifact not found: {individual_path}"
        )

    with open(individual_path, encoding="utf-8") as file:
        raw_obj = cast(object, json.load(file))

    if not isinstance(raw_obj, dict):
        raise ValueError(
            f"Expected JSON object in individual artifact: {individual_path}"
        )

    raw_dict: dict[  # pyright: ignore[reportUnknownVariableType]
        str, object
    ] = raw_obj
    genome_raw = raw_dict.get("genome")
    if not isinstance(genome_raw, list) or not genome_raw:
        raise ValueError(
            "Individual artifact missing non-empty 'genome' list: "
            + f"{individual_path}"
        )

    genome: FlatGenome = []
    for entry in genome_raw:  # pyright: ignore[reportUnknownVariableType]
        if isinstance(entry, bool) or not isinstance(entry, (int, float)):
            raise ValueError(
                "Individual 'genome' must contain finite numbers: "
                + f"{individual_path}"
            )
        value = float(entry)
        if not math.isfinite(value):
            raise ValueError(
                "Individual 'genome' must contain finite numbers: "
                + f"{individual_path}"
            )
        genome.append(value)

    return genome


def _load_scenario_suite_from_path(scenarios_path: Path):
    if not scenarios_path.is_file():
        raise FileNotFoundError(f"Scenarios file not found: {scenarios_path}")

    with open(scenarios_path, encoding="utf-8") as file:
        raw_obj = cast(object, json.load(file))

    if not isinstance(raw_obj, dict):
        raise ValueError(
            f"Expected JSON object in scenarios file: {scenarios_path}"
        )
    json_data: (  # pyright: ignore[reportUnknownVariableType]
        RootJsonSchema
    ) = (  # type: ignore[bad-assignment]  # pyright: ignore[reportAssignmentType]
        raw_obj
    )

    scenario_config: ScenarioConfig = {
        "json_data": json_data,
        "is_deterministic": True,
    }
    return load_scenario_suite(scenario_config)


def _build_controller(
    genome: FlatGenome,
    template: ControllerChromosome,
    controller_name: str,
    settings: KesslerGameSettings,
) -> FuzzyController:
    chromosome = hydrate_chromosome_blueprint(
        flat_genes=genome,
        template=template,
    )
    return FuzzyController(
        chromosome=chromosome,
        name=controller_name,
        settings=settings,
    )


def _build_game_settings(args: DemoPlaybackArgs) -> SettingsDict:
    settings: SettingsDict = {
        "graphics_type": GraphicsType.Tkinter,
        "prints_on": False,
    }
    if args.realtime_multiplier is not None:
        settings["realtime_multiplier"] = args.realtime_multiplier
    if args.frame_skip is not None:
        settings["frame_skip"] = args.frame_skip
    return settings


def _run_demo(args: DemoPlaybackArgs) -> None:
    genome = _load_genome(args.individual_path)
    scenarios = _load_scenario_suite_from_path(args.scenarios_path)
    template = get_default_controller_template()
    game_settings = _build_game_settings(args)
    game = KesslerGame(settings=game_settings)

    for scenario in scenarios:
        controller = _build_controller(
            genome=genome,
            template=template,
            controller_name=args.controller_name,
            settings=DEFAULT_GAME_SETTINGS,
        )
        _ = game.run(scenario=scenario, controllers=[controller])


def main() -> None:
    args = get_demo_playback_args()
    _run_demo(args)


if __name__ == "__main__":
    main()

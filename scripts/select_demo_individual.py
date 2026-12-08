from __future__ import annotations

import json
import math
import multiprocessing as mp
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import polars as pl
from kesslergame import TrainerEnvironment

from asian_asteroid_destroyers.chromosomes import (
    get_default_controller_template,
    hydrate_chromosome_blueprint,
)
from asian_asteroid_destroyers.config import get_demo_selection_args
from asian_asteroid_destroyers.controllers import FuzzyController
from asian_asteroid_destroyers.game_settings import DEFAULT_GAME_SETTINGS
from asian_asteroid_destroyers.scenarios import load_scenario_suite

if TYPE_CHECKING:
    from pathlib import Path

    from kesslergame import Scenario

    from asian_asteroid_destroyers.chromosomes import (
        ControllerChromosome,
        FlatGenome,
    )
    from asian_asteroid_destroyers.config import DemoSelectionArgs
    from asian_asteroid_destroyers.game_settings import KesslerGameSettings
    from asian_asteroid_destroyers.scenarios import (
        RootJsonSchema,
        ScenarioConfig,
    )

_worker_scenarios: list[Scenario] | None = None
_worker_template: ControllerChromosome | None = None


@dataclass(frozen=True)
class _SelectedIndividualArtifact:
    genome: list[float]
    gene_count: int
    total_asteroids_hit: int
    scenarios_evaluated: int
    source_parquet: str

    def to_dict(self) -> dict[str, object]:
        return {
            "genome": self.genome,
            "gene_count": self.gene_count,
            "total_asteroids_hit": self.total_asteroids_hit,
            "scenarios_evaluated": self.scenarios_evaluated,
            "source_parquet": self.source_parquet,
        }


def _parse_finite_gene_list(raw_item: object) -> FlatGenome | None:
    if not isinstance(raw_item, (list, tuple)) or not raw_item:
        return None

    genes: FlatGenome = []
    for entry in cast(Sequence[object], raw_item):
        if isinstance(entry, bool) or not isinstance(entry, (int, float)):
            return None
        value = float(entry)
        if not math.isfinite(value):
            return None
        genes.append(value)

    return genes


def _load_scenario_suite_from_path(scenarios_path: Path) -> list[Scenario]:
    if not scenarios_path.is_file():
        raise FileNotFoundError(f"Scenarios file not found: {scenarios_path}")

    with open(scenarios_path, encoding="utf-8") as file:
        raw_object = cast(object, json.load(file))

    if not isinstance(raw_object, dict):
        raise ValueError(
            f"Expected JSON object in scenarios file: {scenarios_path}"
        )
    json_data: (  # pyright: ignore[reportUnknownVariableType]
        RootJsonSchema
    ) = (  # type: ignore[bad-assignment]  # pyright: ignore[reportAssignmentType]
        raw_object
    )

    scenario_config: ScenarioConfig = {
        "json_data": json_data,
        "is_deterministic": True,
    }
    return load_scenario_suite(scenario_config)


def _extract_candidate_genomes(history_path: Path) -> list[FlatGenome]:
    if not history_path.is_file():
        raise FileNotFoundError(
            f"History Parquet file not found: {history_path}"
        )

    history = pl.read_parquet(
        history_path,  # type: ignore[bad-argument-type]
    )
    if "hall_of_fame" not in history.columns:
        raise ValueError(
            "History Parquet file missing required 'hall_of_fame' column: "
            + f"{history_path}"
        )

    raw_genomes = cast(
        list[object],
        history.select(
            pl.col("hall_of_fame")
            .list.eval(pl.element().struct.field("genome"))
            .list.explode()
            .alias("genome")
        )
        .get_column("genome")
        .drop_nulls()
        .to_list(),
    )

    candidates: list[FlatGenome] = []
    seen: set[tuple[float, ...]] = set()

    for item in raw_genomes:
        genes = _parse_finite_gene_list(item)
        if genes is None:
            continue
        key = tuple(genes)
        if key not in seen:
            seen.add(key)
            candidates.append(genes)

    if not candidates:
        raise ValueError(
            f"No valid finite candidate genomes found in {history_path}"
        )

    return candidates


def _init_worker(scenarios_path: Path) -> None:
    global _worker_scenarios, _worker_template
    _worker_scenarios = _load_scenario_suite_from_path(scenarios_path)
    _worker_template = get_default_controller_template()


def _build_controller(
    genome: FlatGenome,
    template: ControllerChromosome,
    settings: KesslerGameSettings,
) -> FuzzyController:
    chromosome = hydrate_chromosome_blueprint(
        flat_genes=genome,
        template=template,
    )
    return FuzzyController(
        chromosome=chromosome,
        settings=settings,
    )


def _evaluate_candidate_with_scenarios(
    genome: FlatGenome,
    scenarios: Sequence[Scenario],
    template: ControllerChromosome,
) -> tuple[int, int, FlatGenome]:
    game = TrainerEnvironment()
    total_asteroids_hit: int = 0
    total_deaths: int = 0

    for scenario in scenarios:
        controller = _build_controller(
            genome=genome,
            template=template,
            settings=DEFAULT_GAME_SETTINGS,
        )
        score, _ = game.run(scenario=scenario, controllers=[controller])
        total_asteroids_hit += score.teams[0].asteroids_hit
        total_deaths += score.teams[0].deaths

    return total_deaths, total_asteroids_hit, genome


def _evaluate_worker(genome: FlatGenome) -> tuple[int, int, FlatGenome]:
    if _worker_scenarios is None or _worker_template is None:
        raise RuntimeError(
            "Worker state was not initialized before evaluation."
        )
    return _evaluate_candidate_with_scenarios(
        genome=genome,
        scenarios=_worker_scenarios,
        template=_worker_template,
    )


def _select_best_genome(
    candidates: Sequence[FlatGenome],
    scenarios_path: Path,
    workers: int | None,
) -> tuple[FlatGenome, int, int]:
    scenarios = _load_scenario_suite_from_path(scenarios_path)
    scenario_count = len(scenarios)

    if workers is not None and workers <= 0:
        raise ValueError(f"workers must be positive, got: {workers}")

    if workers is not None and workers > 1:
        context = mp.get_context("spawn")
        with context.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(scenarios_path,),
        ) as pool:
            results = pool.map(_evaluate_worker, candidates)
    else:
        template = get_default_controller_template()
        results = [
            _evaluate_candidate_with_scenarios(candidate, scenarios, template)
            for candidate in candidates
        ]

    zero_death_results = [
        (deaths, hits, genome_list)
        for deaths, hits, genome_list in results
        if deaths == 0
    ]

    if not zero_death_results:
        raise RuntimeError(
            "No candidate achieved zero deaths across all demo scenarios."
        )

    _, best_hits, best_genome = max(
        zero_death_results,
        key=lambda item: item[1],
    )
    return best_genome, best_hits, scenario_count


def _write_artifact(
    output_path: Path,
    artifact: _SelectedIndividualArtifact,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(artifact.to_dict(), file, indent=2)
        _ = file.write("\n")


def _select_demo_individual(args: DemoSelectionArgs) -> None:
    candidates = _extract_candidate_genomes(args.history_path)
    best_genome, best_hits, scenario_count = _select_best_genome(
        candidates=candidates,
        scenarios_path=args.scenarios_path,
        workers=args.workers,
    )
    artifact = _SelectedIndividualArtifact(
        genome=best_genome,
        gene_count=len(best_genome),
        total_asteroids_hit=best_hits,
        scenarios_evaluated=scenario_count,
        source_parquet=str(args.history_path),
    )
    _write_artifact(args.output_path, artifact)


def main() -> None:
    args = get_demo_selection_args()
    _select_demo_individual(args)


if __name__ == "__main__":
    main()

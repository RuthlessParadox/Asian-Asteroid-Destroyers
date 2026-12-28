from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from asian_asteroid_destroyers.evokit import (
    Fitness,
    Gene,
    HistoryLogger,
    Individual,
    Logbook,
    ParetoFront,
    Statistics,
    Timer,
    TimeSaver,
    build_toolbox,
    run_nsga_evolution,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from asian_asteroid_destroyers.evokit import (
        EvaluationTask,
        Toolbox,
        TrainingResult,
    )

_WEIGHTS_2D: tuple[float, float] = (1.0, 1.0)


def _seed_scalar(evaluation_seed: int | object) -> float:
    if isinstance(evaluation_seed, int) and not isinstance(
        evaluation_seed,
        bool,
    ):
        return float(evaluation_seed)
    return 0.0


def _sum_and_negate_spread_evaluator(
    task: EvaluationTask[Individual[list[Gene]]],
) -> tuple[float, float]:
    individual = task.individual
    total = sum(individual.genome)
    spread = (
        -max(individual.genome) - min(individual.genome) if individual else 0.0
    )
    return total, spread


def _seed_and_epoch_recording_evaluator(
    task: EvaluationTask[Individual[list[Gene]]],
) -> tuple[float, float]:
    seed_value = _seed_scalar(task.evaluation_seed) % 1_000_000.0
    epoch_value = float(task.pool_epoch)
    base = sum(task.individual.genome)
    return base + seed_value * 1e-6 + epoch_value * 100.0, -base


def _pair_average_mate(
    parent_1: Individual[list[Gene]],
    parent_2: Individual[list[Gene]],
) -> tuple[Individual[list[Gene]], Individual[list[Gene]]]:
    child_1 = Individual[list[Gene]](
        genome=list(
            (a + b) * 0.5 for a, b in zip(parent_1.genome, parent_2.genome)
        ),
        fitness=Fitness(weights=parent_1.fitness.weights),
    )
    child_2 = Individual[list[Gene]](
        genome=list(
            (a * 0.5) + (b * 0.5)
            for a, b in zip(parent_1.genome, parent_2.genome)
        ),
        fitness=Fitness(weights=parent_1.fitness.weights),
    )
    return child_1, child_2


def _increment_first_gene_mutate(
    individual: Individual[list[Gene]],
) -> tuple[Individual[list[Gene]]]:
    mutated = Individual[list[Gene]](
        genome=list(individual.genome),
        fitness=Fitness(weights=individual.fitness.weights),
    )
    mutated_genome = mutated.genome
    if mutated_genome:
        mutated_genome[0] = mutated_genome[0] + 0.25
    else:
        mutated_genome.append(0.25)
    return (mutated,)


def _truncate_parents(
    population: Sequence[Individual[list[Gene]]],
    count: int,
) -> list[Individual[list[Gene]]]:
    output: list[Individual[list[Gene]]] = []
    for i in range(count):
        source = population[i % len(population)]
        output.append(
            Individual[list[Gene]](
                genome=list(source.genome),
                fitness=Fitness(weights=source.fitness.weights),
            )
        )
    return output


def _first_objective_key(individual: Individual[list[Gene]]) -> float:
    values = individual.fitness.values
    if individual.fitness.valid and values is not None:
        return float(values[0])
    return float("-inf")


def _select_top_by_first_objective(
    population: Sequence[Individual[list[Gene]]],
    count: int,
) -> list[Individual[list[Gene]]]:
    ranked = sorted(
        population,
        key=_first_objective_key,
        reverse=True,
    )
    output: list[Individual[list[Gene]]] = []
    for individual in ranked[:count]:
        copy_individual = Individual[list[Gene]](
            genome=list(individual.genome),
            fitness=Fitness(
                weights=individual.fitness.weights,
                values=individual.fitness.values,
            ),
        )
        output.append(copy_individual)
    return output


def _make_toolbox(
    *,
    gene_size: int = 3,
    weights: tuple[float, ...] = _WEIGHTS_2D,
    use_seed_and_epoch_evaluator: bool = False,
) -> Toolbox[list[Gene]]:
    evaluator_function = (
        _seed_and_epoch_recording_evaluator
        if use_seed_and_epoch_evaluator
        else _sum_and_negate_spread_evaluator
    )

    def _make_individual() -> Individual[list[Gene]]:
        return Individual[list[Gene]](
            genome=list(float(i + 1) * 0.1 for i in range(gene_size)),
            fitness=Fitness(weights=weights),
        )

    return build_toolbox(
        evaluation_function=evaluator_function,
        weights=weights,
        individual_factory=_make_individual,
        mate_operator=_pair_average_mate,
        mutate_operator=_increment_first_gene_mutate,
        select_parents_operator=_truncate_parents,
        select_survivors_operator=_select_top_by_first_objective,
    )


@pytest.mark.parametrize(
    (
        "cx_pb",
        "mut_pb",
        "generations",
        "population_size",
        "workers",
        "re_evaluate_interval",
        "initial_pool_epoch",
    ),
    [
        (-0.1, 0.5, 1, 4, 1, None, 0),
        (1.1, 0.5, 1, 4, 1, None, 0),
        (0.5, -0.01, 1, 4, 1, None, 0),
        (0.5, 1.01, 1, 4, 1, None, 0),
        (0.5, 0.5, -1, 4, 1, None, 0),
        (0.5, 0.5, 1, 0, 1, None, 0),
        (0.5, 0.5, 1, -2, 1, None, 0),
        (0.5, 0.5, 1, 4, 0, None, 0),
        (0.5, 0.5, 1, 4, -1, None, 0),
        (0.5, 0.5, 1, 4, 1, 0, 0),
        (0.5, 0.5, 1, 4, 1, -3, 0),
        (0.5, 0.5, 1, 4, 1, None, -1),
        (0.5, 0.5, 1, 4, 1, None, True),
    ],
)
def test_invalid_scalar_parameters_raise_value_error(
    cx_pb: float,
    mut_pb: float,
    generations: int,
    population_size: int,
    workers: int | None,
    re_evaluate_interval: int | None,
    initial_pool_epoch: int,
) -> None:
    toolbox = _make_toolbox()
    with pytest.raises(ValueError):
        _ = run_nsga_evolution(
            toolbox,
            cx_pb=cx_pb,
            mut_pb=mut_pb,
            generations=generations,
            population_size=population_size,
            workers=workers,
            re_evaluate_interval=re_evaluate_interval,
            initial_pool_epoch=initial_pool_epoch,
        )


def test_invalid_start_generation_and_initial_population_raise_value_error() -> (
    None
):
    toolbox = _make_toolbox()
    population_of_four = toolbox.population(4)

    with pytest.raises(ValueError, match="start_generation"):
        _ = run_nsga_evolution(
            toolbox,
            cx_pb=0.5,
            mut_pb=0.5,
            generations=2,
            population_size=4,
            start_generation=0,
            workers=1,
        )

    with pytest.raises(ValueError, match="cannot exceed"):
        _ = run_nsga_evolution(
            toolbox,
            cx_pb=0.5,
            mut_pb=0.5,
            generations=2,
            population_size=4,
            start_generation=4,
            initial_population=population_of_four,
            workers=1,
        )

    with pytest.raises(ValueError, match="cannot be None"):
        _ = run_nsga_evolution(
            toolbox,
            cx_pb=0.5,
            mut_pb=0.5,
            generations=2,
            population_size=4,
            start_generation=2,
            initial_population=None,
            workers=1,
        )

    with pytest.raises(ValueError, match="does not match"):
        _ = run_nsga_evolution(
            toolbox,
            cx_pb=0.5,
            mut_pb=0.5,
            generations=2,
            population_size=4,
            initial_population=population_of_four[:3],
            workers=1,
        )


def test_zero_generations_evaluates_initial_population_only() -> None:
    toolbox = _make_toolbox()
    stats = Statistics[list[Gene]](
        objective_names=("objective_0", "objective_1"),
    )
    logbook = Logbook(schema=stats.polars_schema())

    result = run_nsga_evolution(
        toolbox,
        cx_pb=1.0,
        mut_pb=1.0,
        generations=0,
        population_size=4,
        seed=7,
        master_seed=99,
        workers=1,
        statistics=stats,
        logbook=logbook,
    )

    assert len(result.final_population) == 4
    assert all(
        individual.fitness.valid for individual in result.final_population
    )
    assert logbook.dataframe["generation"].to_list() == [0]


def test_start_generation_past_generations_is_noop_resume() -> None:
    toolbox = _make_toolbox()
    existing_population = toolbox.population(3)
    for individual in existing_population:
        individual.fitness.values = (10.0, -1.0)

    logbook = Logbook()
    result = run_nsga_evolution(
        toolbox,
        cx_pb=0.5,
        mut_pb=0.5,
        generations=2,
        population_size=3,
        workers=1,
        initial_population=existing_population,
        start_generation=3,
        logbook=logbook,
    )

    assert len(result.final_population) == 3
    assert [
        tuple(individual.genome) for individual in result.final_population
    ] == [tuple(individual.genome) for individual in existing_population]
    assert logbook.dataframe.height == 0


def test_mid_point_resume_skips_generation_zero_recording() -> None:
    toolbox = _make_toolbox()
    stats = Statistics[list[Gene]](
        objective_names=("objective_0", "objective_1"),
    )
    logbook = Logbook(schema=stats.polars_schema())
    resumed_population = toolbox.population(4)
    for individual in resumed_population:
        individual.fitness.values = (1.0, -0.5)

    result = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=3,
        population_size=4,
        seed=12,
        master_seed=2026,
        workers=1,
        initial_population=resumed_population,
        start_generation=2,
        statistics=stats,
        logbook=logbook,
    )

    assert logbook.dataframe["generation"].to_list() == [2, 3]
    assert len(result.final_population) == 4


def test_midpoint_resume_preserves_and_advances_pool_epoch() -> None:
    stats = Statistics[list[Gene]](
        objective_names=("objective_0", "objective_1"),
    )
    logbook = Logbook(schema=stats.polars_schema())
    toolbox = _make_toolbox(gene_size=2, use_seed_and_epoch_evaluator=True)
    resumed_population = toolbox.population(2)
    for individual in resumed_population:
        individual.fitness.values = (1.0, -0.5)

    checkpoints: list[tuple[int, int]] = []

    def _on_checkpoint(
        generation: int,
        result_: TrainingResult[list[Gene]],
        pool_epoch: int,
    ) -> None:
        _ = result_
        checkpoints.append((generation, pool_epoch))

    def _refresh_hook(
        generation: int,
        population: Sequence[Individual[list[Gene]]],
        hall_of_fame: object,
    ) -> tuple[int, bool]:
        _ = (population, hall_of_fame)
        if generation == 3:
            return 7, True
        return 4, False

    _ = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=3,
        population_size=2,
        seed=12,
        master_seed=2026,
        workers=1,
        initial_population=resumed_population,
        start_generation=2,
        initial_pool_epoch=4,
        refresh_pool_epoch=_refresh_hook,
        statistics=stats,
        logbook=logbook,
        checkpoint_callback=_on_checkpoint,
    )

    assert checkpoints == [(2, 4), (3, 7)]
    df = logbook.dataframe
    generation_2_mean: float = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 2)["objective_0_mean"].item()
    )
    generation_3_mean: float = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 3)["objective_0_mean"].item()
    )
    assert 400.0 <= generation_2_mean < 500.0
    assert 700.0 <= generation_3_mean < 800.0


def test_initial_population_preserves_already_valid_fitness() -> None:
    toolbox = _make_toolbox(use_seed_and_epoch_evaluator=True)
    initial_population = toolbox.population(3)
    sentinel_fitness = (999.0, -999.0)
    initial_population[0].fitness.values = sentinel_fitness

    result = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=0,
        population_size=3,
        seed=1,
        master_seed=10,
        workers=1,
        initial_population=initial_population,
    )

    assert result.final_population[0].fitness.values == sentinel_fitness
    assert result.final_population[1].fitness.values != sentinel_fitness
    assert result.final_population[2].fitness.values != sentinel_fitness


def test_zero_probabilities_leave_genes_unchanged() -> None:
    toolbox = _make_toolbox(gene_size=2)
    seed_population = toolbox.population(2)
    before = [list(individual.genome) for individual in seed_population]

    result = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=1,
        population_size=2,
        seed=9,
        master_seed=21,
        workers=1,
        initial_population=seed_population,
    )

    after = [list(individual.genome) for individual in result.final_population]
    assert after == before


def test_full_probabilities_transform_genes_and_odd_offspring_tail() -> None:
    initial_population = [
        Individual[list[Gene]](
            genome=[0.2, 0.4],
            fitness=Fitness(weights=_WEIGHTS_2D),
        ),
        Individual[list[Gene]](
            genome=[0.5, 0.6],
            fitness=Fitness(weights=_WEIGHTS_2D),
        ),
        Individual[list[Gene]](
            genome=[0.4, 0.5],
            fitness=Fitness(weights=_WEIGHTS_2D),
        ),
    ]

    def _make_individual() -> Individual[list[Gene]]:
        return Individual[list[Gene]](
            genome=[0.0, 0.0],
            fitness=Fitness(weights=_WEIGHTS_2D),
        )

    toolbox = build_toolbox(
        evaluation_function=_sum_and_negate_spread_evaluator,
        weights=_WEIGHTS_2D,
        individual_factory=_make_individual,
        mate_operator=_pair_average_mate,
        mutate_operator=_increment_first_gene_mutate,
        select_parents_operator=_truncate_parents,
        select_survivors_operator=_select_top_by_first_objective,
    )

    result = run_nsga_evolution(
        toolbox,
        cx_pb=1.0,
        mut_pb=1.0,
        generations=1,
        population_size=3,
        seed=4,
        master_seed=15,
        workers=1,
        initial_population=initial_population,
    )

    top_genes = [
        list(individual.genome) for individual in result.final_population
    ]
    assert len(top_genes) == 3
    assert any(genes == pytest.approx([0.6, 0.5]) for genes in top_genes)
    assert any(genes == pytest.approx([0.65, 0.5]) for genes in top_genes)


def test_survivor_selection_receives_combined_population_and_offspring() -> (
    None
):
    seen_candidate_counts: list[int] = []

    def _recording_survivor_select(
        population: Sequence[Individual[list[Gene]]],
        count: int,
    ) -> list[Individual[list[Gene]]]:
        seen_candidate_counts.append(len(population))
        return _select_top_by_first_objective(population, count)

    def _make_individual() -> Individual[list[Gene]]:
        return Individual[list[Gene]](
            genome=[0.2, 0.4],
            fitness=Fitness(weights=_WEIGHTS_2D),
        )

    toolbox = build_toolbox(
        evaluation_function=_sum_and_negate_spread_evaluator,
        weights=_WEIGHTS_2D,
        individual_factory=_make_individual,
        mate_operator=_pair_average_mate,
        mutate_operator=_increment_first_gene_mutate,
        select_parents_operator=_truncate_parents,
        select_survivors_operator=_recording_survivor_select,
    )

    population_size = 4
    result = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=1.0,
        generations=2,
        population_size=population_size,
        seed=11,
        master_seed=33,
        workers=1,
    )

    assert seen_candidate_counts == [population_size * 2, population_size * 2]
    assert len(result.final_population) == population_size


def test_deterministic_with_same_seed_and_master_seed() -> None:
    toolbox_a = _make_toolbox(use_seed_and_epoch_evaluator=True)
    toolbox_b = _make_toolbox(use_seed_and_epoch_evaluator=True)

    result_a = run_nsga_evolution(
        toolbox_a,
        cx_pb=0.8,
        mut_pb=0.8,
        generations=3,
        population_size=4,
        seed=1234,
        master_seed=5678,
        workers=1,
        initial_pool_epoch=2,
    )
    result_b = run_nsga_evolution(
        toolbox_b,
        cx_pb=0.8,
        mut_pb=0.8,
        generations=3,
        population_size=4,
        seed=1234,
        master_seed=5678,
        workers=1,
        initial_pool_epoch=2,
    )

    genes_a = [
        list(individual.genome) for individual in result_a.final_population
    ]
    genes_b = [
        list(individual.genome) for individual in result_b.final_population
    ]
    fitnesses_a = [
        individual.fitness.values for individual in result_a.final_population
    ]
    fitnesses_b = [
        individual.fitness.values for individual in result_b.final_population
    ]

    assert genes_a == genes_b
    assert fitnesses_a == fitnesses_b


def test_different_master_seed_changes_evaluated_fitness() -> None:
    toolbox_a = _make_toolbox(use_seed_and_epoch_evaluator=True)
    toolbox_b = _make_toolbox(use_seed_and_epoch_evaluator=True)

    result_a = run_nsga_evolution(
        toolbox_a,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=1,
        population_size=3,
        seed=42,
        master_seed=111,
        workers=1,
    )
    result_b = run_nsga_evolution(
        toolbox_b,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=1,
        population_size=3,
        seed=42,
        master_seed=222,
        workers=1,
    )

    fitnesses_a = [
        individual.fitness.values for individual in result_a.final_population
    ]
    fitnesses_b = [
        individual.fitness.values for individual in result_b.final_population
    ]
    assert fitnesses_a != fitnesses_b


def test_evaluation_task_receives_initial_pool_epoch_and_seed() -> None:
    def _epoch_and_seed_evaluator(
        task: EvaluationTask[Individual[list[Gene]]],
    ) -> tuple[float, float]:
        seed_value = _seed_scalar(task.evaluation_seed)
        base_total, base_spread = _sum_and_negate_spread_evaluator(task)
        return (
            base_total + float(task.pool_epoch) * 100.0,
            base_spread - (seed_value * 1e-6),
        )

    stats = Statistics[list[Gene]](
        objective_names=("objective_0", "objective_1"),
    )
    logbook = Logbook(schema=stats.polars_schema())
    toolbox = build_toolbox(
        evaluation_function=_epoch_and_seed_evaluator,
        weights=_WEIGHTS_2D,
        individual_factory=(
            lambda: Individual[list[Gene]](
                genome=[0.2, 0.4],
                fitness=Fitness(weights=_WEIGHTS_2D),
            )
        ),
        mate_operator=_pair_average_mate,
        mutate_operator=_increment_first_gene_mutate,
        select_parents_operator=_truncate_parents,
        select_survivors_operator=_select_top_by_first_objective,
    )

    result = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=1,
        population_size=2,
        seed=1,
        master_seed=77,
        workers=1,
        re_evaluate_interval=1,
        initial_pool_epoch=5,
        statistics=stats,
        logbook=logbook,
    )

    totals = [
        individual.fitness.values[0]
        for individual in result.final_population
        if individual.fitness.values is not None
    ]
    assert len(totals) == 2
    assert all(500.0 <= total < 600.0 for total in totals)

    df = logbook.dataframe
    generation_0_spread: float = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 0)["objective_1_mean"].item()
    )
    generation_1_spread: float = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 1)["objective_1_mean"].item()
    )
    assert generation_0_spread != generation_1_spread


def test_refresh_pool_epoch_advances_epoch_and_forces_survivor_reeval() -> (
    None
):
    stats = Statistics[list[Gene]](
        objective_names=("objective_0", "objective_1"),
    )
    logbook = Logbook(schema=stats.polars_schema())
    hof = ParetoFront[list[Gene]]()
    toolbox = _make_toolbox(gene_size=2, use_seed_and_epoch_evaluator=True)

    hook_calls: list[tuple[int, int, bool]] = []
    current_epoch = 0

    def _refresh_hook(
        generation: int,
        population: Sequence[Individual[list[Gene]]],
        hall_of_fame: object,
    ) -> tuple[int, bool]:
        nonlocal current_epoch
        hook_calls.append((generation, len(population), hall_of_fame is hof))
        if generation == 2:
            current_epoch = 10
            return current_epoch, True
        return current_epoch, False

    _ = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=3,
        population_size=2,
        seed=10,
        master_seed=50,
        workers=1,
        refresh_pool_epoch=_refresh_hook,
        hall_of_fame=hof,
        statistics=stats,
        logbook=logbook,
    )

    assert hook_calls == [(1, 2, True), (2, 2, True), (3, 2, True)]

    df = logbook.dataframe
    generation_1_mean: float = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 1)["objective_0_mean"].item()
    )
    generation_2_mean: float = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 2)["objective_0_mean"].item()
    )
    generation_3_mean: float = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 3)["objective_0_mean"].item()
    )

    assert generation_1_mean < 100.0
    assert 1000.0 <= generation_2_mean < 1100.0
    assert 1000.0 <= generation_3_mean < 1100.0
    assert abs(generation_3_mean - generation_2_mean) < 1.0


def test_refresh_pool_epoch_unchanged_epoch_still_forces_survivor_reeval() -> (
    None
):
    toolbox = _make_toolbox(gene_size=2, use_seed_and_epoch_evaluator=True)
    initial_population = toolbox.population(2)
    sentinel_fitness = (999.0, -999.0)
    for individual in initial_population:
        individual.fitness.values = sentinel_fitness

    def _refresh_same_epoch(
        generation: int,
        population: Sequence[Individual[list[Gene]]],
        hall_of_fame: object,
    ) -> tuple[int, bool]:
        _ = (generation, population, hall_of_fame)
        return 1, True

    result = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=1,
        population_size=2,
        seed=10,
        master_seed=50,
        workers=1,
        initial_population=initial_population,
        initial_pool_epoch=1,
        refresh_pool_epoch=_refresh_same_epoch,
    )

    assert all(
        individual.fitness.values != sentinel_fitness
        for individual in result.final_population
    )


def test_refresh_pool_epoch_advances_epoch_without_forcing_survivor_reeval() -> (
    None
):
    toolbox = _make_toolbox(gene_size=2, use_seed_and_epoch_evaluator=True)
    initial_population = toolbox.population(2)
    sentinel_fitness = (999.0, -999.0)
    for individual in initial_population:
        individual.fitness.values = sentinel_fitness

    checkpoints: list[tuple[int, int]] = []

    def _on_checkpoint(
        generation: int,
        result_: TrainingResult[list[Gene]],
        pool_epoch: int,
    ) -> None:
        _ = result_
        checkpoints.append((generation, pool_epoch))

    def _epoch_only_refresh(
        generation: int,
        population: Sequence[Individual[list[Gene]]],
        hall_of_fame: object,
    ) -> tuple[int, bool]:
        _ = (generation, population)
        assert hall_of_fame is None
        return 2, False

    result = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=1,
        population_size=2,
        seed=10,
        master_seed=50,
        workers=1,
        initial_population=initial_population,
        initial_pool_epoch=1,
        refresh_pool_epoch=_epoch_only_refresh,
        hall_of_fame=None,
        checkpoint_callback=_on_checkpoint,
    )

    assert checkpoints == [(0, 1), (1, 2)]
    assert all(
        individual.fitness.values == sentinel_fitness
        for individual in result.final_population
    )


def test_refresh_pool_epoch_unchanged_does_not_force_survivor_reeval() -> None:
    stats = Statistics[list[Gene]](
        objective_names=("objective_0", "objective_1"),
    )
    logbook = Logbook(schema=stats.polars_schema())
    toolbox = _make_toolbox(gene_size=2, use_seed_and_epoch_evaluator=True)

    def _noop_refresh(
        generation: int,
        population: Sequence[Individual[list[Gene]]],
        hall_of_fame: object,
    ) -> tuple[int, bool]:
        _ = (generation, population, hall_of_fame)
        return 3, False

    _ = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=2,
        population_size=2,
        seed=10,
        master_seed=50,
        workers=1,
        initial_pool_epoch=3,
        refresh_pool_epoch=_noop_refresh,
        statistics=stats,
        logbook=logbook,
    )

    df = logbook.dataframe
    generation_0_mean: float = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 0)["objective_0_mean"].item()
    )
    generation_1_mean: float = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 1)["objective_0_mean"].item()
    )
    generation_2_mean: float = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 2)["objective_0_mean"].item()
    )

    assert 300.0 <= generation_0_mean < 400.0
    assert 300.0 <= generation_1_mean < 400.0
    assert 300.0 <= generation_2_mean < 400.0
    assert abs(generation_1_mean - generation_0_mean) < 1.0
    assert abs(generation_2_mean - generation_1_mean) < 1.0


@pytest.mark.parametrize(
    ("hook_return", "match_pattern"),
    [
        ((-1, True), "pool_epoch"),
        ((True, True), "pool_epoch"),
        ((0, True), "regressed"),
    ],
)
def test_refresh_pool_epoch_invalid_transition_raises_value_error(
    hook_return: tuple[int, bool],
    match_pattern: str,
) -> None:
    toolbox = _make_toolbox()

    def _bad_refresh(
        generation: int,
        population: Sequence[Individual[list[Gene]]],
        hall_of_fame: object,
    ) -> tuple[int, bool]:
        _ = (generation, population, hall_of_fame)
        return hook_return

    with pytest.raises(ValueError, match=match_pattern):
        _ = run_nsga_evolution(
            toolbox,
            cx_pb=0.0,
            mut_pb=0.0,
            generations=1,
            population_size=2,
            seed=1,
            master_seed=1,
            workers=1,
            initial_pool_epoch=1,
            refresh_pool_epoch=_bad_refresh,
        )


def test_re_evaluate_interval_skips_non_matching_and_updates_matching() -> (
    None
):
    stats = Statistics[list[Gene]](
        objective_names=("objective_0", "objective_1"),
    )
    logbook = Logbook(schema=stats.polars_schema())
    toolbox = _make_toolbox(gene_size=2, use_seed_and_epoch_evaluator=True)

    result = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=2,
        population_size=2,
        seed=10,
        master_seed=50,
        workers=1,
        re_evaluate_interval=2,
        statistics=stats,
        logbook=logbook,
    )

    df = logbook.dataframe
    generation_1_objective_0: float = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 1)["objective_0_mean"].item()
    )
    generation_2_objective_0: float = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 2)["objective_0_mean"].item()
    )

    assert generation_1_objective_0 != generation_2_objective_0
    assert len(result.final_population) == 2
    assert all(
        individual.fitness.valid for individual in result.final_population
    )


def test_observers_and_checkpoint_callback_wiring() -> None:
    toolbox = _make_toolbox()
    hall_of_fame = ParetoFront[list[Gene]]()
    stats = Statistics[list[Gene]](
        objective_names=("objective_0", "objective_1"),
    )
    logbook = Logbook(schema=stats.polars_schema())
    history_logger = HistoryLogger[list[Gene]]()
    timer = Timer()
    time_saver = TimeSaver()
    seen_checkpoints: list[tuple[int, int]] = []

    def _on_checkpoint(
        generation: int,
        result_: TrainingResult[list[Gene]],
        pool_epoch: int,
    ) -> None:
        seen_checkpoints.append((generation, pool_epoch))
        assert len(result_.final_population) == 4

    def _refresh_at_gen_2(
        generation: int,
        population: Sequence[Individual[list[Gene]]],
        hall_of_fame_: object,
    ) -> tuple[int, bool]:
        _ = (population, hall_of_fame_)
        return (4, True) if generation == 2 else (2, False)

    result = run_nsga_evolution(
        toolbox,
        cx_pb=0.5,
        mut_pb=0.5,
        generations=2,
        population_size=4,
        seed=np.random.default_rng(2026),
        master_seed=88,
        workers=1,
        initial_pool_epoch=2,
        refresh_pool_epoch=_refresh_at_gen_2,
        hall_of_fame=hall_of_fame,
        statistics=stats,
        training_timer=timer,
        logbook=logbook,
        history_logger=history_logger,
        time_saver=time_saver,
        checkpoint_callback=_on_checkpoint,
    )

    assert result.hall_of_fame is hall_of_fame
    assert result.logbook is logbook
    assert result.history_logger is history_logger
    assert result.time_saver is time_saver
    assert len(hall_of_fame) > 0
    assert logbook.dataframe["generation"].to_list() == [0, 1, 2]
    assert history_logger.dataframe["generation"].to_list() == [0, 1, 2]
    assert time_saver.dataframe["generation"].to_list() == [1, 2]
    assert (time_saver.dataframe["training_time"] >= 0.0).all()
    assert seen_checkpoints == [(0, 2), (1, 2), (2, 4)]


def test_history_logger_gated_on_hall_of_fame() -> None:
    toolbox = _make_toolbox()
    history_logger = HistoryLogger[list[Gene]]()

    _ = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=1,
        population_size=3,
        seed=1,
        master_seed=1,
        workers=1,
        hall_of_fame=None,
        history_logger=history_logger,
    )

    assert history_logger.dataframe.height == 0


def test_time_saver_gated_on_training_timer() -> None:
    toolbox = _make_toolbox()
    time_saver = TimeSaver()

    _ = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=2,
        population_size=3,
        seed=1,
        master_seed=1,
        workers=1,
        training_timer=None,
        time_saver=time_saver,
    )

    assert time_saver.dataframe.height == 0


@pytest.mark.slow
def test_multi_worker_pool_execution() -> None:
    toolbox = _make_toolbox(use_seed_and_epoch_evaluator=True)
    result = run_nsga_evolution(
        toolbox,
        cx_pb=0.5,
        mut_pb=0.5,
        generations=1,
        population_size=4,
        seed=21,
        master_seed=404,
        workers=2,
        initial_pool_epoch=1,
    )
    assert len(result.final_population) == 4
    assert all(
        isinstance(individual.fitness, Fitness) and individual.fitness.valid
        for individual in result.final_population
    )

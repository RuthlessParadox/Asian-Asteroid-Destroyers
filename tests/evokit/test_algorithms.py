from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from asian_asteroid_destroyers.evokit import (
    Fitness,
    HistoryLogger,
    Logbook,
    ParetoFront,
    Statistics,
    Timer,
    TimeSaver,
    build_toolbox,
    get_individual_class,
    run_nsga_evolution,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from asian_asteroid_destroyers.evokit import (
        Individual,
        Population,
        Toolbox,
        TrainingResult,
    )

_WEIGHTS_2D: tuple[float, float] = (1.0, 1.0)


def _sum_and_negate_spread_evaluator(
    individual: Individual,
    generation_seed: int | Sequence[int],
) -> tuple[float, float]:
    _ = generation_seed
    total = float(sum(individual))
    spread = -float(max(individual) - min(individual)) if individual else 0.0
    return total, spread


def _seed_recording_evaluator(
    individual: Individual,
    generation_seed: int | Sequence[int],
) -> tuple[float, float]:
    seed_value = (
        float(generation_seed)
        if isinstance(generation_seed, int)
        else float(sum(generation_seed))
    )
    base = float(sum(individual))
    return base + seed_value * 1e-6, -base


def _pair_average_mate(
    parent_1: Individual,
    parent_2: Individual,
) -> tuple[Individual, Individual]:
    individual_class = get_individual_class(parent_1.fitness.weights)
    child_1 = individual_class(
        (a + b) * 0.5 for a, b in zip(parent_1, parent_2)
    )
    child_2 = individual_class(
        (a * 0.5) + (b * 0.5) for a, b in zip(parent_1, parent_2)
    )
    return child_1, child_2


def _increment_first_gene_mutate(
    individual: Individual,
) -> tuple[Individual]:
    individual_class = get_individual_class(individual.fitness.weights)
    mutated = individual_class(individual)
    if mutated:
        mutated[0] = mutated[0] + 0.25
    else:
        mutated.append(0.25)
    return (mutated,)


def _truncate_parents(
    population: Population,
    count: int,
) -> list[Individual]:
    output: list[Individual] = []
    for i in range(count):
        source = population[i % len(population)]
        individual_class = get_individual_class(source.fitness.weights)
        output.append(individual_class(source))
    return output


def _first_objective_key(individual: Individual) -> float:
    values = individual.fitness.values
    if individual.fitness.valid and values is not None:
        return float(values[0])
    return float("-inf")


def _select_top_by_first_objective(
    population: Population,
    count: int,
) -> list[Individual]:
    ranked = sorted(
        population,
        key=_first_objective_key,
        reverse=True,
    )
    output: list[Individual] = []
    for individual in ranked[:count]:
        individual_class = get_individual_class(individual.fitness.weights)
        copy_individual = individual_class(individual)
        values = individual.fitness.values
        if individual.fitness.valid and values is not None:
            copy_individual.fitness.values = values
        output.append(copy_individual)
    return output


def _make_toolbox(
    *,
    gene_size: int = 3,
    weights: tuple[float, ...] = _WEIGHTS_2D,
    evaluator: object = _sum_and_negate_spread_evaluator,
) -> Toolbox:
    evaluator_function = (
        _sum_and_negate_spread_evaluator
        if evaluator is _sum_and_negate_spread_evaluator
        else _seed_recording_evaluator
    )
    individual_class = get_individual_class(weights)

    def _make_individual() -> Individual:
        return individual_class(float(i + 1) * 0.1 for i in range(gene_size))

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
    ),
    [
        (-0.1, 0.5, 1, 4, 1, None),
        (1.1, 0.5, 1, 4, 1, None),
        (0.5, -0.01, 1, 4, 1, None),
        (0.5, 1.01, 1, 4, 1, None),
        (0.5, 0.5, -1, 4, 1, None),
        (0.5, 0.5, 1, 0, 1, None),
        (0.5, 0.5, 1, -2, 1, None),
        (0.5, 0.5, 1, 4, 0, None),
        (0.5, 0.5, 1, 4, -1, None),
        (0.5, 0.5, 1, 4, 1, 0),
        (0.5, 0.5, 1, 4, 1, -3),
    ],
)
def test_invalid_scalar_parameters_raise_value_error(
    cx_pb: float,
    mut_pb: float,
    generations: int,
    population_size: int,
    workers: int | None,
    re_evaluate_interval: int | None,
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
    stats = Statistics(objective_names=("objective_0", "objective_1"))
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
    assert [tuple(individual) for individual in result.final_population] == [
        tuple(individual) for individual in existing_population
    ]
    assert logbook.dataframe.height == 0


def test_mid_point_resume_skips_generation_zero_recording() -> None:
    toolbox = _make_toolbox()
    stats = Statistics(objective_names=("objective_0", "objective_1"))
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


def test_initial_population_preserves_already_valid_fitness() -> None:
    toolbox = _make_toolbox(evaluator=_seed_recording_evaluator)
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
    before = [list(individual) for individual in seed_population]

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

    after = [list(individual) for individual in result.final_population]
    assert after == before


def test_full_probabilities_transform_genes_and_odd_offspring_tail() -> None:
    individual_class = get_individual_class(_WEIGHTS_2D)
    initial_population = [
        individual_class([0.2, 0.4]),
        individual_class([0.5, 0.6]),
        individual_class([0.4, 0.5]),
    ]

    def _make_individual() -> Individual:
        return individual_class([0.0, 0.0])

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

    top_genes = [list(individual) for individual in result.final_population]
    assert len(top_genes) == 3
    assert any(genes == pytest.approx([0.6, 0.5]) for genes in top_genes)
    assert any(genes == pytest.approx([0.65, 0.5]) for genes in top_genes)


def test_survivor_selection_receives_combined_population_and_offspring() -> (
    None
):
    seen_candidate_counts: list[int] = []

    def _recording_survivor_select(
        population: Population,
        count: int,
    ) -> list[Individual]:
        seen_candidate_counts.append(len(population))
        return _select_top_by_first_objective(population, count)

    individual_class = get_individual_class(_WEIGHTS_2D)

    def _make_individual() -> Individual:
        return individual_class([0.2, 0.4])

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
    toolbox_a = _make_toolbox(evaluator=_seed_recording_evaluator)
    toolbox_b = _make_toolbox(evaluator=_seed_recording_evaluator)

    result_a = run_nsga_evolution(
        toolbox_a,
        cx_pb=0.8,
        mut_pb=0.8,
        generations=3,
        population_size=4,
        seed=1234,
        master_seed=5678,
        workers=1,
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
    )

    genes_a = [list(individual) for individual in result_a.final_population]
    genes_b = [list(individual) for individual in result_b.final_population]
    fitnesses_a = [
        individual.fitness.values for individual in result_a.final_population
    ]
    fitnesses_b = [
        individual.fitness.values for individual in result_b.final_population
    ]

    assert genes_a == genes_b
    assert fitnesses_a == fitnesses_b


def test_different_master_seed_changes_evaluated_fitness() -> None:
    toolbox_a = _make_toolbox(evaluator=_seed_recording_evaluator)
    toolbox_b = _make_toolbox(evaluator=_seed_recording_evaluator)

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


def test_re_evaluate_interval_skips_non_matching_and_updates_matching() -> (
    None
):
    stats = Statistics(objective_names=("objective_0", "objective_1"))
    logbook = Logbook(schema=stats.polars_schema())
    toolbox = _make_toolbox(gene_size=2, evaluator=_seed_recording_evaluator)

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
    generation_1_objective_0 = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 1)["objective_0_mean"].item()
    )
    generation_2_objective_0 = (  # pyright: ignore[reportAny]
        df.filter(df["generation"] == 2)["objective_0_mean"].item()
    )

    assert generation_1_objective_0 != generation_2_objective_0
    assert len(result.final_population) == 2
    assert all(
        individual.fitness.valid for individual in result.final_population
    )


def test_observers_and_checkpoint_callback_wiring() -> None:
    toolbox = _make_toolbox()
    hall_of_fame = ParetoFront()
    stats = Statistics(objective_names=("objective_0", "objective_1"))
    logbook = Logbook(schema=stats.polars_schema())
    history_logger = HistoryLogger()
    timer = Timer()
    time_saver = TimeSaver()
    seen_generations: list[int] = []

    def _on_checkpoint(generation: int, result_: TrainingResult) -> None:
        seen_generations.append(generation)
        assert len(result_.final_population) == 4

    result = run_nsga_evolution(
        toolbox,
        cx_pb=0.5,
        mut_pb=0.5,
        generations=2,
        population_size=4,
        seed=np.random.default_rng(2026),
        master_seed=88,
        workers=1,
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
    assert seen_generations == [0, 1, 2]


def test_history_logger_gated_on_hall_of_fame() -> None:
    toolbox = _make_toolbox()
    history_logger = HistoryLogger()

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
    toolbox = _make_toolbox()
    result = run_nsga_evolution(
        toolbox,
        cx_pb=0.5,
        mut_pb=0.5,
        generations=1,
        population_size=4,
        seed=21,
        master_seed=404,
        workers=2,
    )
    assert len(result.final_population) == 4
    assert all(
        isinstance(individual.fitness, Fitness) and individual.fitness.valid
        for individual in result.final_population
    )

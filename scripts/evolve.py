from __future__ import annotations

import signal
from typing import TYPE_CHECKING

import dill
import numpy as np

from asian_asteroid_destroyers.chromosomes import (
    clamp_genome_values_in_place,
    create_gate_indices,
    create_geometry_repair_maps,
    flatten_chromosome,
    get_default_controller_template,
)
from asian_asteroid_destroyers.config import get_evolution_args
from asian_asteroid_destroyers.evaluation import FuzzyFitnessEvaluator
from asian_asteroid_destroyers.evokit import (
    HallOfFame,
    HistoryLogger,
    Logbook,
    Statistics,
    Timer,
    TimeSaver,
    build_toolbox,
    cx_fuzzy_blend,
    get_individual_class,
    mut_fuzzy_gaussian,
    run_nsga_evolution,
    sel_nsga_3,
    sel_random,
)
from asian_asteroid_destroyers.infrastructure import (
    EmergencySaver,
    create_experiment_directory,
    load_resumption_workspace,
    make_checkpoint_saver,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from asian_asteroid_destroyers.config import EvolutionArgs
    from asian_asteroid_destroyers.evokit import Individual, TrainingResult


class _MultiprocessingEvaluationWorker:
    __slots__: tuple[str, ...] = ("evaluator",)
    evaluator: FuzzyFitnessEvaluator

    def __init__(self, evaluator: FuzzyFitnessEvaluator) -> None:
        self.evaluator = evaluator

    def __call__(
        self,
        individual: Individual,
        evaluation_seed: int | Sequence[int],
    ) -> tuple[float, ...]:
        return self.evaluator.evaluate_individual(individual, evaluation_seed)


def _run_evolution(args: EvolutionArgs) -> None:
    dill.settings["recurse"] = True

    template = get_default_controller_template()
    baseline_genes = np.asarray(flatten_chromosome(template), dtype=np.float64)
    flat_genes_length = baseline_genes.size
    weights = (1.0, 1.0, 1.0, -1.0)

    if args.resume_from is not None:
        data_directory = args.resume_from
        print(f"Resuming evolution context from: {data_directory.name}")

        workspace = load_resumption_workspace(data_directory)

        if args.generations <= workspace.last_generation:
            raise ValueError(
                "Horizon Conflict: Your target limit "
                + f"'--generations {args.generations}' has already been "
                + "reached or exceeded by this checkpoint (Current progress: "
                + f"generation {workspace.last_generation}). Please supply a "
                + "higher '--generations' value to extend training."
            )

        algorithm = workspace.algorithm
        start_generation = workspace.last_generation + 1
        rng = workspace.rng
        master_seed = workspace.master_seed

        logbook = workspace.saved_state.logbook
        history_logger = workspace.saved_state.history_logger
        time_saver = workspace.saved_state.time_saver
        population = workspace.saved_state.final_population
        hall_of_fame = workspace.saved_state.hall_of_fame
    else:
        print("Commencing a fresh evolutionary workspace...")
        data_directory = create_experiment_directory()
        algorithm = run_nsga_evolution
        start_generation = 1
        master_seed = (
            args.master_seed
            if args.master_seed is not None
            else int(np.random.default_rng().integers(1, 2**31 - 1))
        )
        rng = np.random.default_rng(master_seed)
        logbook = Logbook()
        history_logger = HistoryLogger()
        time_saver = TimeSaver()
        hall_of_fame = HallOfFame()
        population = None

    runtime_evaluator = FuzzyFitnessEvaluator(
        template=template,
        profile_path=args.scenarios_path,
    )

    triangular_array, trapezoidal_array = create_geometry_repair_maps(template)
    gate_indices = create_gate_indices(template)
    individual_class = get_individual_class(weights)
    seed_baseline_probability = 0.2

    def fuzzy_individual_factory() -> Individual:
        if rng.random() < seed_baseline_probability:
            genes = baseline_genes + rng.normal(
                0.0,
                0.08,
                size=flat_genes_length,
            )
        else:
            genes = rng.uniform(-1.0, 1.0, size=flat_genes_length)

        clamp_genome_values_in_place(
            genes,
            gate_indices,
            triangular_array,
            trapezoidal_array,
        )
        return individual_class(
            genes.tolist(),  # pyright: ignore[reportAny]
        )

    mate_operator = cx_fuzzy_blend(template=template, rng=rng, alpha=0.25)
    mutate_operator = mut_fuzzy_gaussian(
        template=template,
        rng=rng,
        mu=0.0,
        sigma=0.04,
        independent_probability=0.08,
    )

    select_parents_operator = sel_random(seed=rng)
    select_survivors_operator = sel_nsga_3(
        objective_count=4,
        subdivisions=4,
        seed=rng,
    )

    statistics = Statistics()
    training_timer = Timer()
    evaluation_worker = _MultiprocessingEvaluationWorker(runtime_evaluator)

    toolbox = build_toolbox(
        evaluation_function=evaluation_worker,
        gene_size=flat_genes_length,
        weights=weights,
        individual_factory=fuzzy_individual_factory,
        mate_operator=mate_operator,
        mutate_operator=mutate_operator,
        select_parents_operator=select_parents_operator,
        select_survivors_operator=select_survivors_operator,
    )

    emergency_saver = EmergencySaver(
        output_directory=data_directory,
        rng=rng,
        algorithm=algorithm,
        master_seed=master_seed,
    )
    periodic_saver = make_checkpoint_saver(
        output_directory=data_directory,
        rng=rng,
        algorithm=algorithm,
        master_seed=master_seed,
        save_interval=args.save_interval,
    )

    _ = signal.signal(signal.SIGINT, emergency_saver.handle_interrupt)

    def combined_callback(generation: int, state: TrainingResult) -> None:
        emergency_saver.update_state(generation, state)
        periodic_saver(generation, state)

    print("Commencing evolutionary loop...")
    final_result = algorithm(
        toolbox=toolbox,
        cx_pb=args.cx_pb,
        mut_pb=args.mut_pb,
        generations=args.generations,
        population_size=args.population_size,
        seed=rng,
        master_seed=master_seed,
        workers=args.workers,
        re_evaluate_interval=args.re_evaluate_interval,
        hall_of_fame=hall_of_fame,
        logbook=logbook,
        history_logger=history_logger,
        statistics=statistics,
        training_timer=training_timer,
        time_saver=time_saver,
        checkpoint_callback=combined_callback,
        initial_population=population,
        start_generation=start_generation,
    )

    print("\nEvolutionary horizon run successfully finished.")

    final_logbook = final_result.logbook
    if final_logbook is not None:
        final_logbook.save_parquet(
            data_directory / "final_logbook.parquet",
        )
    final_history_logger = final_result.history_logger
    if final_history_logger is not None:
        final_history_logger.save_parquet(
            data_directory / "final_history.parquet",
        )
    final_time_saver = final_result.time_saver
    if final_time_saver is not None:
        final_time_saver.save_parquet(
            data_directory / "final_times.parquet",
        )
    print("Final run assets secured to disk.")


def main() -> None:
    args = get_evolution_args()
    _run_evolution(args)


if __name__ == "__main__":
    main()

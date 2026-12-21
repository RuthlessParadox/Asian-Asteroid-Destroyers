from __future__ import annotations

import signal
from pathlib import Path
from typing import TYPE_CHECKING

import dill
import numpy as np

from asian_asteroid_destroyers.chromosomes import (
    clamp_and_repair_genome,
    create_gate_indices,
    create_geometry_repair_maps,
    flatten_chromosome,
    get_default_controller_template,
    hydrate_chromosome_blueprint,
)
from asian_asteroid_destroyers.config import get_evolution_args
from asian_asteroid_destroyers.evaluation import FuzzyFitnessEvaluator
from asian_asteroid_destroyers.evokit import (
    HistoryLogger,
    Logbook,
    ParetoFront,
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
    iter_active_recorders,
    load_resumption_workspace,
    make_checkpoint_saver,
)
from asian_asteroid_destroyers.opponent_pool_store import (
    CachedOpponentPoolLoader,
    OpponentSpec,
    pool_epoch_path,
    write_opponent_pool_epoch,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from asian_asteroid_destroyers.chromosomes import ControllerChromosome
    from asian_asteroid_destroyers.config import EvolutionArgs
    from asian_asteroid_destroyers.evokit import (
        EvaluationTask,
        HallOfFame,
        Individual,
        Population,
        TrainingResult,
    )

_OBJECTIVE_NAMES: tuple[str, str, str, str, str] = (
    "hit_fraction",
    "accuracy",
    "survival_fraction",
    "deaths",
    "asteroid_margin",
)
_DEATHS_OBJECTIVE_INDEX = 3
_MAX_HOF_OPPONENTS = 3


class _MultiprocessingEvaluationWorker:
    __slots__: tuple[str, ...] = ("evaluator",)
    evaluator: FuzzyFitnessEvaluator

    def __init__(self, evaluator: FuzzyFitnessEvaluator) -> None:
        self.evaluator = evaluator

    def __call__(self, task: EvaluationTask) -> tuple[float, ...]:
        return self.evaluator.evaluate_task(task)


def _zero_death_fraction(population: Population) -> float:
    if not population:
        raise ValueError(
            "Cannot compute zero_death_fraction for an empty population."
        )

    zero_death_count = 0
    for individual in population:
        values = individual.fitness.values
        if not individual.fitness.valid or values is None:
            raise ValueError(
                "Cannot compute zero_death_fraction from an individual "
                + "without valid fitness values."
            )
        try:
            deaths = values[_DEATHS_OBJECTIVE_INDEX]
        except IndexError as error:
            raise IndexError(
                f"Objective index {_DEATHS_OBJECTIVE_INDEX} is out of bounds "
                + f"for fitness with {len(values)} values."
            ) from error
        if deaths == 0.0:
            zero_death_count += 1

    return zero_death_count / len(population)


def _objective_minimization_vector(
    individual: Individual,
    weights: tuple[float, ...],
) -> npt.NDArray[np.float64]:
    fitness = individual.fitness
    values = fitness.values
    if not fitness.valid or values is None or len(values) != len(weights):
        raise ValueError(
            "HallOfFame contains an individual without valid fitness values "
            + "matching the configured objective weights."
        )
    signs = np.asarray(
        [-1.0 if weight > 0.0 else 1.0 for weight in weights],
        dtype=np.float64,
    )
    return np.asarray(values, dtype=np.float64) * signs


def _select_diverse_hall_of_fame_indices(
    items: Sequence[Individual],
    weights: tuple[float, ...],
    max_snapshots: int,
) -> list[int]:
    if max_snapshots <= 0 or not items:
        return []

    count = len(items)
    if count <= max_snapshots:
        return list(range(count))

    matrix = np.vstack(
        [
            _objective_minimization_vector(individual, weights)
            for individual in items
        ]
    )
    mins: npt.NDArray[np.float64] = (  # pyright: ignore[reportAny]
        np.min(matrix, axis=0)
    )
    maxs: npt.NDArray[np.float64] = (  # pyright: ignore[reportAny]
        np.max(matrix, axis=0)
    )
    spans = np.where((maxs - mins) > 1e-12, maxs - mins, 1.0)
    norm = (matrix - mins) / spans

    selected: list[int] = []

    margin_index = int(np.argmin(matrix[:, 4]))
    selected.append(margin_index)

    if max_snapshots >= 2:

        def hit_key(i: int) -> tuple[np.float64, np.float64]:
            return matrix[i, 0], matrix[i, 3]

        best_hit_index = min(
            (i for i in range(count) if i not in selected),
            key=hit_key,
        )
        selected.append(best_hit_index)

    while len(selected) < max_snapshots:
        remaining = [i for i in range(count) if i not in selected]
        chosen_norm = norm[selected]
        best_index = max(
            remaining,
            key=lambda i: float(
                np.min(  # pyright: ignore[reportAny]
                    np.sum(  # pyright: ignore[reportAny]
                        (  # pyright: ignore[reportAny]
                            chosen_norm - norm[i]
                        )
                        ** 2,
                        axis=1,
                    ),
                )
            ),
        )
        selected.append(best_index)

    return selected


def _build_opponent_pool_from_hall_of_fame(
    hall_of_fame: HallOfFame | None,
    template: ControllerChromosome,
    weights: tuple[float, ...],
    generation: int,
) -> tuple[OpponentSpec, ...]:
    pool = [OpponentSpec(kind="heuristic", label="anchor")]
    if hall_of_fame is None:
        return tuple(pool)

    items = hall_of_fame.items
    indices = _select_diverse_hall_of_fame_indices(
        items,
        weights,
        _MAX_HOF_OPPONENTS,
    )
    for slot, index in enumerate(indices):
        individual = items[index]
        chromosome = hydrate_chromosome_blueprint(individual[:], template)
        pool.append(
            OpponentSpec(
                kind="chromosome",
                chromosome=chromosome,
                label=f"hof_gen{generation}_slot{slot}_index{index}",
            )
        )
    return tuple(pool)


def _run_evolution(args: EvolutionArgs) -> None:
    dill.settings["recurse"] = True

    template = get_default_controller_template()
    baseline_genes = np.asarray(flatten_chromosome(template), dtype=np.float64)
    flat_genes_length = baseline_genes.size
    weights = (1.0, 1.0, 1.0, -1.0, 1.0)

    statistics = Statistics(
        objective_names=_OBJECTIVE_NAMES,
        extra_metrics={"zero_death_fraction": _zero_death_fraction},
    )
    logbook_schema = statistics.polars_schema()

    population_size = args.population_size

    if args.resume_from is not None:
        data_directory = Path(args.resume_from)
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
        current_pool_epoch = workspace.pool_epoch
        rng = workspace.rng
        master_seed = workspace.master_seed

        logbook = workspace.saved_state.logbook
        history_logger = workspace.saved_state.history_logger
        time_saver = workspace.saved_state.time_saver
        population = workspace.saved_state.final_population
        hall_of_fame = workspace.saved_state.hall_of_fame

        pool_directory = data_directory / "opponent_pools"
        expected_pool_file = pool_epoch_path(
            pool_directory,
            current_pool_epoch,
        )
        if not expected_pool_file.is_file():
            raise FileNotFoundError(
                "Missing opponent pool snapshot for resumed epoch "
                + f"{current_pool_epoch}: {expected_pool_file}"
            )
    else:
        print("Commencing a fresh evolutionary workspace...")
        data_directory = Path(create_experiment_directory())
        algorithm = run_nsga_evolution
        start_generation = 1
        current_pool_epoch = 0
        master_seed = (
            args.master_seed
            if args.master_seed is not None
            else int(np.random.default_rng().integers(1, 2**31 - 1))
        )
        rng = np.random.default_rng(master_seed)
        logbook = Logbook(schema=logbook_schema)
        history_logger = HistoryLogger()
        time_saver = TimeSaver()
        hall_of_fame = ParetoFront(max_size=2 * population_size, seed=rng)
        population = None

        pool_directory = data_directory / "opponent_pools"
        _ = write_opponent_pool_epoch(
            pool_directory,
            current_pool_epoch,
            (OpponentSpec(kind="heuristic", label="anchor"),),
        )

    pool_loader = CachedOpponentPoolLoader(pool_directory)
    runtime_evaluator = FuzzyFitnessEvaluator(
        template=template,
        profile_path=args.scenarios_path,
        pool_loader=pool_loader,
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

        clamp_and_repair_genome(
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
        objective_count=5,
        subdivisions=4,
        seed=rng,
    )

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

    def combined_callback(
        generation: int,
        state: TrainingResult,
        pool_epoch: int,
    ) -> None:
        emergency_saver.update_state(generation, state, pool_epoch)
        periodic_saver(generation, state, pool_epoch)

    refresh_interval = args.re_evaluate_interval
    active_epoch = current_pool_epoch

    def refresh_pool_epoch(
        generation: int,
        _population: Population,
        hall_of_fame_: HallOfFame | None,
    ) -> tuple[int, bool]:
        nonlocal active_epoch
        if generation % refresh_interval != 0:
            return active_epoch, False

        next_epoch = active_epoch + 1
        next_pool = _build_opponent_pool_from_hall_of_fame(
            hall_of_fame_,
            template,
            weights,
            generation,
        )
        _ = write_opponent_pool_epoch(pool_directory, next_epoch, next_pool)
        active_epoch = next_epoch
        return active_epoch, True

    print("Commencing evolutionary loop...")
    final_result = algorithm(
        toolbox=toolbox,
        cx_pb=args.cx_pb,
        mut_pb=args.mut_pb,
        generations=args.generations,
        population_size=population_size,
        seed=rng,
        master_seed=master_seed,
        workers=args.workers,
        re_evaluate_interval=args.re_evaluate_interval,
        initial_pool_epoch=current_pool_epoch,
        refresh_pool_epoch=refresh_pool_epoch,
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

    for spec, recorder in iter_active_recorders(final_result):
        recorder.save_parquet(spec.path(data_directory, "final"))

    print("Final run assets secured to disk.")


def main() -> None:
    args = get_evolution_args()
    _run_evolution(args)


if __name__ == "__main__":
    main()

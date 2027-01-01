from __future__ import annotations

import signal
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from pathos.multiprocessing import ProcessPool

from .batch import PopulationBatch
from .hall_of_fame import HallOfFame
from .seeding import derive_generation_seed

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from types import TracebackType

    import numpy.typing as npt
    from typing_extensions import Self

    from .history_logger import HistoryLogger
    from .individual import Individual
    from .logbook import Logbook
    from .statistics import Statistics
    from .time_saver import TimeSaver
    from .timer import Timer
    from .toolbox import Toolbox
    from .types import EvaluationTask, FitnessEvaluator, GenomeArray

PoolRefreshHook = Callable[
    [int, PopulationBatch, HallOfFame | None],
    tuple[int, bool],
]


class TaskPool(Protocol):
    def __enter__(self) -> Self: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
        /,
    ) -> bool | None: ...

    def map(
        self,
        f: Callable[[EvaluationTask], tuple[float, ...]],
        iterable: list[EvaluationTask],
    ) -> Iterable[tuple[float, ...]]: ...


PoolFactory = Callable[[int | None], TaskPool]


@dataclass(frozen=True, slots=True)
class TrainingResult:
    final_population: PopulationBatch
    logbook: Logbook | None
    history_logger: HistoryLogger | None
    time_saver: TimeSaver | None
    hall_of_fame: HallOfFame | None


CheckpointCallback = Callable[[int, TrainingResult, int], None]


@dataclass(frozen=True, slots=True)
class _ArrayEvaluationTask:
    genome: GenomeArray
    evaluation_seed: int | Sequence[int]
    pool_epoch: int


class EvolutionAlgorithm(Protocol):
    __name__: str
    __module__: str

    def __call__(
        self,
        toolbox: Toolbox,
        cx_pb: float,
        mut_pb: float,
        generations: int,
        population_size: int,
        *,
        seed: int | np.random.Generator | None = None,
        master_seed: int | None = None,
        workers: int | None = None,
        pool_factory: PoolFactory | None = None,
        re_evaluate_interval: int | None = None,
        initial_pool_epoch: int = 0,
        refresh_pool_epoch: PoolRefreshHook | None = None,
        hall_of_fame: HallOfFame | None = None,
        statistics: Statistics | None = None,
        training_timer: Timer | None = None,
        logbook: Logbook | None = None,
        history_logger: HistoryLogger | None = None,
        time_saver: TimeSaver | None = None,
        checkpoint_callback: CheckpointCallback | None = None,
        initial_population: PopulationBatch | None = None,
        start_generation: int = 1,
    ) -> TrainingResult: ...


def run_nsga_evolution(
    toolbox: Toolbox,
    cx_pb: float,
    mut_pb: float,
    generations: int,
    population_size: int,
    *,
    seed: int | np.random.Generator | None = None,
    master_seed: int | None = None,
    workers: int | None = None,
    pool_factory: PoolFactory | None = None,
    re_evaluate_interval: int | None = None,
    initial_pool_epoch: int = 0,
    refresh_pool_epoch: PoolRefreshHook | None = None,
    hall_of_fame: HallOfFame | None = None,
    statistics: Statistics | None = None,
    training_timer: Timer | None = None,
    logbook: Logbook | None = None,
    history_logger: HistoryLogger | None = None,
    time_saver: TimeSaver | None = None,
    checkpoint_callback: CheckpointCallback | None = None,
    initial_population: PopulationBatch | None = None,
    start_generation: int = 1,
) -> TrainingResult:
    _validate_parameters(
        cx_pb=cx_pb,
        mut_pb=mut_pb,
        generations=generations,
        population_size=population_size,
        initial_population=initial_population,
        start_generation=start_generation,
        re_evaluate_interval=re_evaluate_interval,
        initial_pool_epoch=initial_pool_epoch,
    )

    resolved_master_seed = (
        master_seed
        if master_seed is not None
        else int(np.random.default_rng().integers(1, 2**31 - 1))
    )

    rng = (
        seed
        if isinstance(seed, np.random.Generator)
        else np.random.default_rng(seed)
    )

    if initial_population is not None:
        population = initial_population
    else:
        initial_individuals = toolbox.population(population_size)
        population = PopulationBatch.from_individuals(initial_individuals)

    current_pool_epoch = initial_pool_epoch
    resolved_pool_factory = (
        pool_factory if pool_factory is not None else _create_process_pool
    )

    with resolved_pool_factory(workers) as executor:
        if start_generation == 1:
            _evaluate_batch(
                pool=executor,
                evaluate_function=toolbox.evaluate,
                batch=population,
                generation_seed=derive_generation_seed(
                    resolved_master_seed,
                    0,
                ),
                pool_epoch=current_pool_epoch,
            )
            _record_generation_metrics(
                generation=0,
                population=population,
                pool_epoch=current_pool_epoch,
                hall_of_fame=hall_of_fame,
                statistics=statistics,
                training_timer=None,
                logbook=logbook,
                history_logger=history_logger,
                time_saver=None,
                checkpoint_callback=checkpoint_callback,
            )

        for generation in range(start_generation, generations + 1):
            if training_timer is not None:
                training_timer.start()

            generation_seed = derive_generation_seed(
                resolved_master_seed,
                generation,
            )

            parent_indices = toolbox.select_parent_indices(
                population,
                population_size,
            )
            offspring = population.clone_rows(parent_indices)

            _apply_batch_crossover(toolbox, offspring, cx_pb, rng)
            _apply_batch_mutation(toolbox, offspring, mut_pb, rng)

            pool_changed = False
            if refresh_pool_epoch is not None:
                next_epoch, pool_changed = refresh_pool_epoch(
                    generation,
                    population,
                    hall_of_fame,
                )
                current_pool_epoch = _validate_pool_transition(
                    current_epoch=current_pool_epoch,
                    next_epoch=next_epoch,
                    generation=generation,
                )

            should_re_evaluate_survivors = pool_changed or (
                re_evaluate_interval is not None
                and generation % re_evaluate_interval == 0
            )
            if should_re_evaluate_survivors:
                population.fitness_valid[:] = False

            _evaluate_batch(
                pool=executor,
                evaluate_function=toolbox.evaluate,
                batch=offspring,
                generation_seed=generation_seed,
                pool_epoch=current_pool_epoch,
            )

            if should_re_evaluate_survivors:
                _evaluate_batch(
                    pool=executor,
                    evaluate_function=toolbox.evaluate,
                    batch=population,
                    generation_seed=generation_seed,
                    pool_epoch=current_pool_epoch,
                )

            combined = PopulationBatch.concatenate([population, offspring])
            survivor_indices = toolbox.select_survivor_indices(
                combined,
                population_size,
            )
            population = combined.clone_rows(survivor_indices)

            _record_generation_metrics(
                generation=generation,
                population=population,
                pool_epoch=current_pool_epoch,
                hall_of_fame=hall_of_fame,
                statistics=statistics,
                training_timer=training_timer,
                logbook=logbook,
                history_logger=history_logger,
                time_saver=time_saver,
                checkpoint_callback=checkpoint_callback,
            )

    return TrainingResult(
        final_population=population,
        logbook=logbook,
        history_logger=history_logger,
        time_saver=time_saver,
        hall_of_fame=hall_of_fame,
    )


def _validate_non_negative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or value < 0:
        raise ValueError(
            f"'{name}' must be a non-negative integer. Got: {value!r}"
        )


def _validate_pool_transition(
    *,
    current_epoch: int,
    next_epoch: int,
    generation: int,
) -> int:
    _validate_non_negative_int(next_epoch, "pool_epoch")
    if next_epoch < current_epoch:
        raise ValueError(
            f"Pool epoch regressed at generation {generation}: "
            + f"{current_epoch} -> {next_epoch}."
        )
    return next_epoch


def _validate_parameters(
    *,
    cx_pb: float,
    mut_pb: float,
    generations: int,
    population_size: int,
    initial_population: PopulationBatch | None,
    start_generation: int,
    re_evaluate_interval: int | None,
    initial_pool_epoch: int,
) -> None:
    if not (0.0 <= cx_pb <= 1.0):
        raise ValueError(
            "Crossover probability 'cx_pb' must be between 0.0 and 1.0. "
            + f"Got: {cx_pb}"
        )
    if not (0.0 <= mut_pb <= 1.0):
        raise ValueError(
            "Mutation probability 'mut_pb' must be between 0.0 and 1.0. "
            + f"Got: {mut_pb}"
        )
    if generations < 0:
        raise ValueError(
            "Number of generations 'n_gen' must be non-negative. "
            + f"Got: {generations}"
        )
    if population_size <= 0:
        raise ValueError(
            "Population size 'population_size' must be a positive integer. "
            + f"Got: {population_size}"
        )
    if re_evaluate_interval is not None and re_evaluate_interval <= 0:
        raise ValueError(
            "'re_evaluate_interval' must be a positive integer or None. "
            + f"Got: {re_evaluate_interval}"
        )
    _validate_non_negative_int(initial_pool_epoch, "initial_pool_epoch")
    if start_generation < 1:
        raise ValueError(
            "Start generation 'start_generation' must be a positive integer. "
            + f"Got: {start_generation}"
        )
    if start_generation > generations + 1:
        raise ValueError(
            f"Start generation 'start_generation' ({start_generation}) "
            + f"cannot exceed 'generations' + 1 ({generations + 1})."
        )
    if start_generation > 1 and initial_population is None:
        raise ValueError(
            "Initial population 'initial_population' cannot be None with "
            + f"mid-point generation {start_generation}."
        )
    if (
        initial_population is not None
        and initial_population.size != population_size
    ):
        raise ValueError(
            "The length of 'initial_population' "
            + f"({initial_population.size}) does not match "
            + f"'population_size' ({population_size})."
        )


def _create_process_pool(workers: int | None) -> TaskPool:
    if workers is not None:
        if workers <= 0:
            raise ValueError(
                f"'workers' must be a positive integer or None. Got: {workers}"
            )
        return ProcessPool(initializer=_ignore_sigint, nodes=workers)
    return ProcessPool(initializer=_ignore_sigint)


def _ignore_sigint() -> None:
    _ = signal.signal(signal.SIGINT, signal.SIG_IGN)


def _make_evaluation_task(
    genome: npt.NDArray[np.float64],
    evaluation_seed: int,
    pool_epoch: int,
) -> EvaluationTask:
    return _ArrayEvaluationTask(
        genome=genome,
        evaluation_seed=evaluation_seed,
        pool_epoch=pool_epoch,
    )


def _evaluate_batch(
    pool: TaskPool,
    evaluate_function: FitnessEvaluator,
    batch: PopulationBatch,
    generation_seed: int,
    pool_epoch: int,
) -> None:
    _validate_non_negative_int(pool_epoch, "pool_epoch")
    invalid_indices = batch.invalid_indices()
    if invalid_indices.size == 0:
        return

    tasks = [
        _make_evaluation_task(
            genome=np.ascontiguousarray(
                batch.genomes[row_index],
                dtype=np.float64,
            ),
            evaluation_seed=generation_seed,
            pool_epoch=pool_epoch,
        )
        for row_index in invalid_indices.tolist()  # pyright: ignore[reportAny]
    ]
    fitnesses = list(pool.map(evaluate_function, tasks))

    for (
        row_index,  # pyright: ignore[reportAny]
        fitness_values,
    ) in zip(
        invalid_indices.tolist(),  # pyright: ignore[reportAny]
        fitnesses,
    ):
        batch.fitness_values[row_index] = fitness_values
        batch.fitness_valid[row_index] = True


def _apply_batch_crossover(
    toolbox: Toolbox,
    offspring: PopulationBatch,
    cx_pb: float,
    rng: np.random.Generator,
) -> None:
    pair_count = offspring.size // 2
    if pair_count == 0:
        return

    active_pairs = rng.random(size=pair_count) < cx_pb
    active_pair_indices = np.flatnonzero(active_pairs)
    if active_pair_indices.size == 0:
        return

    even_rows = active_pair_indices * 2
    odd_rows = even_rows + 1

    genomes_1 = offspring.genomes[even_rows].copy()
    genomes_2 = offspring.genomes[odd_rows].copy()
    toolbox.mate_batch(genomes_1, genomes_2)

    offspring.genomes[even_rows] = genomes_1
    offspring.genomes[odd_rows] = genomes_2
    offspring.fitness_valid[even_rows] = False
    offspring.fitness_valid[odd_rows] = False


def _apply_batch_mutation(
    toolbox: Toolbox,
    offspring: PopulationBatch,
    mut_pb: float,
    rng: np.random.Generator,
) -> None:
    if offspring.size == 0:
        return

    active_mask = rng.random(size=offspring.size) < mut_pb
    active_indices = np.flatnonzero(active_mask)
    if active_indices.size == 0:
        return

    mutated_genomes = offspring.genomes[active_indices].copy()
    toolbox.mutate_batch(mutated_genomes)

    offspring.genomes[active_indices] = mutated_genomes
    offspring.fitness_valid[active_indices] = False


def _record_generation_metrics(
    *,
    generation: int,
    population: PopulationBatch,
    pool_epoch: int,
    hall_of_fame: HallOfFame | None,
    statistics: Statistics | None,
    training_timer: Timer | None,
    logbook: Logbook | None,
    history_logger: HistoryLogger | None,
    time_saver: TimeSaver | None,
    checkpoint_callback: CheckpointCallback | None,
) -> None:
    elapsed_time: float | None = None
    if training_timer is not None:
        elapsed_time = training_timer.stop()

    if elapsed_time is not None and time_saver is not None:
        time_saver.record(generation, elapsed_time)

    boundary_population: Sequence[Individual] | None = None
    if hall_of_fame is not None or statistics is not None:
        boundary_population = population.to_individuals()

    if hall_of_fame is not None and boundary_population is not None:
        hall_of_fame.update(boundary_population)

    if (
        statistics is not None
        and logbook is not None
        and boundary_population is not None
    ):
        logbook.record(generation, statistics.compile(boundary_population))

    if history_logger is not None and hall_of_fame is not None:
        history_logger.record(generation, hall_of_fame)

    if checkpoint_callback is not None:
        checkpoint_callback(
            generation,
            TrainingResult(
                final_population=population,
                logbook=logbook,
                history_logger=history_logger,
                time_saver=time_saver,
                hall_of_fame=hall_of_fame,
            ),
            pool_epoch,
        )

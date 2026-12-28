from __future__ import annotations

import signal
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

import numpy as np
from pathos.multiprocessing import ProcessPool

from .hall_of_fame import HallOfFame
from .individual import Individual
from .seeding import derive_generation_seed

if TYPE_CHECKING:
    from collections.abc import Iterable, MutableSequence

    from .history_logger import HistoryLogger
    from .logbook import Logbook
    from .statistics import Statistics
    from .time_saver import TimeSaver
    from .timer import Timer
    from .toolbox import Toolbox
    from .types import EvaluationTask, FitnessEvaluator

GenomeT = TypeVar("GenomeT")


@dataclass(frozen=True, slots=True)
class TrainingResult(Generic[GenomeT]):
    final_population: Sequence[Individual[GenomeT]]
    logbook: Logbook | None
    history_logger: HistoryLogger[GenomeT] | None
    time_saver: TimeSaver | None
    hall_of_fame: HallOfFame[GenomeT] | None


class _SeededEvaluationTask(Generic[GenomeT]):
    __slots__: tuple[str, ...] = (
        "_individual",
        "_evaluation_seed",
        "_pool_epoch",
    )

    _individual: Individual[GenomeT]
    _evaluation_seed: int | Sequence[int]
    _pool_epoch: int

    def __init__(
        self,
        individual: Individual[GenomeT],
        evaluation_seed: int | Sequence[int],
        pool_epoch: int,
    ) -> None:
        self._individual = individual
        self._evaluation_seed = evaluation_seed
        self._pool_epoch = pool_epoch

    @property
    def individual(self) -> Individual[GenomeT]:
        return self._individual

    @property
    def evaluation_seed(self) -> int | Sequence[int]:
        return self._evaluation_seed

    @property
    def pool_epoch(self) -> int:
        return self._pool_epoch


PoolRefreshHook = Callable[
    [int, Sequence[Individual[GenomeT]], HallOfFame[GenomeT] | None],
    tuple[int, bool],
]
CheckpointCallback = Callable[[int, TrainingResult[GenomeT], int], None]


class EvolutionAlgorithm(Protocol[GenomeT]):
    __name__: str
    __module__: str

    def __call__(
        self,
        toolbox: Toolbox[GenomeT],
        cx_pb: float,
        mut_pb: float,
        generations: int,
        population_size: int,
        *,
        seed: int | np.random.Generator | None = None,
        master_seed: int | None = None,
        workers: int | None = None,
        re_evaluate_interval: int | None = None,
        initial_pool_epoch: int = 0,
        refresh_pool_epoch: PoolRefreshHook[GenomeT] | None = None,
        hall_of_fame: HallOfFame[GenomeT] | None = None,
        statistics: Statistics[GenomeT] | None = None,
        training_timer: Timer | None = None,
        logbook: Logbook | None = None,
        history_logger: HistoryLogger[GenomeT] | None = None,
        time_saver: TimeSaver | None = None,
        checkpoint_callback: CheckpointCallback[GenomeT] | None = None,
        initial_population: Sequence[Individual[GenomeT]] | None = None,
        start_generation: int = 1,
    ) -> TrainingResult[GenomeT]: ...


def run_nsga_evolution(
    toolbox: Toolbox[GenomeT],
    cx_pb: float,
    mut_pb: float,
    generations: int,
    population_size: int,
    *,
    seed: int | np.random.Generator | None = None,
    master_seed: int | None = None,
    workers: int | None = None,
    re_evaluate_interval: int | None = None,
    initial_pool_epoch: int = 0,
    refresh_pool_epoch: PoolRefreshHook[GenomeT] | None = None,
    hall_of_fame: HallOfFame[GenomeT] | None = None,
    statistics: Statistics[GenomeT] | None = None,
    training_timer: Timer | None = None,
    logbook: Logbook | None = None,
    history_logger: HistoryLogger[GenomeT] | None = None,
    time_saver: TimeSaver | None = None,
    checkpoint_callback: CheckpointCallback[GenomeT] | None = None,
    initial_population: Sequence[Individual[GenomeT]] | None = None,
    start_generation: int = 1,
) -> TrainingResult[GenomeT]:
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
    population: Sequence[Individual[GenomeT]] = (
        initial_population
        if initial_population is not None
        else toolbox.population(population_size)
    )
    current_pool_epoch = initial_pool_epoch

    with _create_process_pool(workers) as executor:
        if start_generation == 1:
            _evaluate_seeded_individuals(
                pool=executor,
                evaluate_function=toolbox.evaluate,
                individuals=population,
                generation_seed=derive_generation_seed(
                    resolved_master_seed, 0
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

            parents = toolbox.select_parents(population, population_size)
            offspring: list[Individual[GenomeT]] = [
                toolbox.clone(individual) for individual in parents
            ]

            _apply_crossover(toolbox, offspring, cx_pb, rng)
            _apply_mutation(toolbox, offspring, mut_pb, rng)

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
                for individual in population:
                    if individual.fitness.valid:
                        individual.fitness.invalidate()

            _evaluate_seeded_individuals(
                pool=executor,
                evaluate_function=toolbox.evaluate,
                individuals=offspring,
                generation_seed=generation_seed,
                pool_epoch=current_pool_epoch,
            )

            if should_re_evaluate_survivors:
                _evaluate_seeded_individuals(
                    pool=executor,
                    evaluate_function=toolbox.evaluate,
                    individuals=population,
                    generation_seed=generation_seed,
                    pool_epoch=current_pool_epoch,
                )

            population = toolbox.select_survivors(
                [*population, *offspring],
                population_size,
            )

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
    initial_population: Sequence[Individual[GenomeT]] | None,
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
        and len(initial_population) != population_size
    ):
        raise ValueError(
            f"The length of 'initial_population' ({len(initial_population)}) "
            + f"does not match 'population_size' ({population_size})."
        )


def _create_process_pool(workers: int | None) -> ProcessPool:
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
    individual: Individual[GenomeT],
    evaluation_seed: int,
    pool_epoch: int,
) -> EvaluationTask[Individual[GenomeT]]:
    return _SeededEvaluationTask(
        individual=individual,
        evaluation_seed=evaluation_seed,
        pool_epoch=pool_epoch,
    )


def _evaluate_seeded_individuals(
    pool: ProcessPool,
    evaluate_function: FitnessEvaluator[GenomeT],
    individuals: Sequence[Individual[GenomeT]],
    generation_seed: int,
    pool_epoch: int,
) -> None:
    _validate_non_negative_int(pool_epoch, "pool_epoch")
    invalid = [
        individual
        for individual in individuals
        if not individual.fitness.valid
    ]
    if not invalid:
        return

    tasks = [
        _make_evaluation_task(
            individual=individual,
            evaluation_seed=generation_seed,
            pool_epoch=pool_epoch,
        )
        for individual in invalid
    ]
    typed_map: Callable[
        [
            Callable[[EvaluationTask[Individual[GenomeT]]], tuple[float, ...]],
            list[EvaluationTask[Individual[GenomeT]]],
        ],
        Iterable[tuple[float, ...]],
    ] = pool.map
    fitnesses = list(typed_map(evaluate_function, tasks))
    for individual, fitness in zip(invalid, fitnesses):
        individual.fitness.values = fitness


def _apply_crossover(
    toolbox: Toolbox[GenomeT],
    offspring: MutableSequence[Individual[GenomeT]],
    cx_pb: float,
    rng: np.random.Generator,
) -> None:
    for i in range(1, len(offspring), 2):
        if rng.random() < cx_pb:
            offspring[i - 1], offspring[i] = toolbox.mate(
                offspring[i - 1],
                offspring[i],
            )
            offspring[i - 1].fitness.invalidate()
            offspring[i].fitness.invalidate()


def _apply_mutation(
    toolbox: Toolbox[GenomeT],
    offspring: MutableSequence[Individual[GenomeT]],
    mut_pb: float,
    rng: np.random.Generator,
) -> None:
    for i in range(len(offspring)):
        if rng.random() < mut_pb:
            (offspring[i],) = toolbox.mutate(offspring[i])
            offspring[i].fitness.invalidate()


def _record_generation_metrics(
    *,
    generation: int,
    population: Sequence[Individual[GenomeT]],
    pool_epoch: int,
    hall_of_fame: HallOfFame[GenomeT] | None,
    statistics: Statistics[GenomeT] | None,
    training_timer: Timer | None,
    logbook: Logbook | None,
    history_logger: HistoryLogger[GenomeT] | None,
    time_saver: TimeSaver | None,
    checkpoint_callback: CheckpointCallback[GenomeT] | None,
) -> None:
    elapsed_time: float | None = None
    if training_timer is not None:
        elapsed_time = training_timer.stop()

    if elapsed_time is not None and time_saver is not None:
        time_saver.record(generation, elapsed_time)

    if hall_of_fame is not None:
        hall_of_fame.update(population)

    if statistics is not None and logbook is not None:
        logbook.record(generation, statistics.compile(population))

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

from __future__ import annotations

from itertools import count
from typing import TYPE_CHECKING

import numpy as np
import pytest

from asian_asteroid_destroyers.evokit import (
    HistoryLogger,
    Logbook,
    ParetoFront,
    PopulationBatch,
    Statistics,
    Timer,
    TimeSaver,
    build_toolbox,
    derive_generation_seed,
    run_nsga_evolution,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from types import TracebackType

    from typing_extensions import Self

    from asian_asteroid_destroyers.evokit import (
        EvaluationTask,
        GenomeArray,
        HallOfFame,
        IndexArray,
        SelectionBatch,
        TaskPool,
        Toolbox,
        TrainingResult,
    )


class _InProcessPool:
    def __init__(self) -> None:
        self.entered: bool = False
        self.exited: bool = False
        self.exit_exception: BaseException | None = None
        self.map_call_sizes: list[int] = []
        self.evaluated_tasks: list[EvaluationTask] = []

    def __enter__(self) -> Self:
        self.entered = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
        /,
    ) -> bool | None:
        self.exited = True
        self.exit_exception = exc_val
        return None

    def map(
        self,
        f: Callable[[EvaluationTask], tuple[float, ...]],
        iterable: list[EvaluationTask],
    ) -> Iterable[tuple[float, ...]]:
        self.map_call_sizes.append(len(iterable))
        results: list[tuple[float, ...]] = []
        for task in iterable:
            self.evaluated_tasks.append(task)
            results.append(f(task))
        return results


def _make_pool_factory(
    pool: _InProcessPool,
) -> Callable[[int | None], TaskPool]:
    def _factory(_workers: int | None) -> TaskPool:
        return pool

    return _factory


def _sum_genome_evaluator(task: EvaluationTask) -> tuple[float, ...]:
    return (float(np.sum(task.genome)),)


def _select_first_n(batch: SelectionBatch, k: int) -> IndexArray:
    return np.arange(min(k, batch.size), dtype=np.intp)


def _noop_mate(_genomes_1: GenomeArray, _genomes_2: GenomeArray) -> None:
    pass


def _noop_mutate(_genomes: GenomeArray) -> None:
    pass


def _make_toolbox(
    evaluator: Callable[
        [EvaluationTask],
        tuple[float, ...],
    ] = _sum_genome_evaluator,
    *,
    gene_size: int = 2,
    weights: tuple[float, ...] = (1.0,),
) -> Toolbox:
    return build_toolbox(
        evaluation_function=evaluator,
        weights=weights,
        gene_size=gene_size,
        rng=np.random.default_rng(7),
        mate_batch_operator=_noop_mate,
        mutate_batch_operator=_noop_mutate,
        select_parent_indices_operator=_select_first_n,
        select_survivor_indices_operator=_select_first_n,
    )


def _make_valid_batch(
    size: int,
    gene_size: int = 2,
    *,
    weights: tuple[float, ...] = (1.0,),
    fitness_value: float = 1.0,
) -> PopulationBatch:
    genomes = np.arange(size * gene_size, dtype=np.float64).reshape(
        size,
        gene_size,
    )
    fitness_values = np.full(
        (size, len(weights)),
        fitness_value,
        dtype=np.float64,
    )
    fitness_valid = np.ones((size,), dtype=bool)
    return PopulationBatch(
        genomes=genomes,
        fitness_values=fitness_values,
        fitness_valid=fitness_valid,
        weights=weights,
    )


@pytest.mark.parametrize("bad_pb", [-0.1, 1.1, float("nan")])
def test_invalid_cx_pb_raises(bad_pb: float) -> None:
    pool = _InProcessPool()
    with pytest.raises(ValueError, match="cx_pb"):
        _ = run_nsga_evolution(
            _make_toolbox(),
            cx_pb=bad_pb,
            mut_pb=0.0,
            generations=1,
            population_size=2,
            pool_factory=_make_pool_factory(pool),
        )


@pytest.mark.parametrize("bad_pb", [-0.1, 1.1, float("nan")])
def test_invalid_mut_pb_raises(bad_pb: float) -> None:
    pool = _InProcessPool()
    with pytest.raises(ValueError, match="mut_pb"):
        _ = run_nsga_evolution(
            _make_toolbox(),
            cx_pb=0.0,
            mut_pb=bad_pb,
            generations=1,
            population_size=2,
            pool_factory=_make_pool_factory(pool),
        )


def test_negative_generations_raises() -> None:
    pool = _InProcessPool()
    with pytest.raises(ValueError, match="n_gen"):
        _ = run_nsga_evolution(
            _make_toolbox(),
            cx_pb=0.0,
            mut_pb=0.0,
            generations=-1,
            population_size=2,
            pool_factory=_make_pool_factory(pool),
        )


@pytest.mark.parametrize("bad_size", [0, -2])
def test_non_positive_population_size_raises(bad_size: int) -> None:
    pool = _InProcessPool()
    with pytest.raises(ValueError, match="population_size"):
        _ = run_nsga_evolution(
            _make_toolbox(),
            cx_pb=0.0,
            mut_pb=0.0,
            generations=1,
            population_size=bad_size,
            pool_factory=_make_pool_factory(pool),
        )


@pytest.mark.parametrize("bad_interval", [0, -1])
def test_non_positive_re_evaluate_interval_raises(bad_interval: int) -> None:
    pool = _InProcessPool()
    with pytest.raises(ValueError, match="re_evaluate_interval"):
        _ = run_nsga_evolution(
            _make_toolbox(),
            cx_pb=0.0,
            mut_pb=0.0,
            generations=1,
            population_size=2,
            re_evaluate_interval=bad_interval,
            pool_factory=_make_pool_factory(pool),
        )


@pytest.mark.parametrize("bad_epoch", [-1, True])
def test_invalid_initial_pool_epoch_raises(bad_epoch: int) -> None:
    pool = _InProcessPool()
    with pytest.raises(ValueError, match="initial_pool_epoch"):
        _ = run_nsga_evolution(
            _make_toolbox(),
            cx_pb=0.0,
            mut_pb=0.0,
            generations=1,
            population_size=2,
            initial_pool_epoch=bad_epoch,
            pool_factory=_make_pool_factory(pool),
        )


def test_start_generation_validation() -> None:
    pool = _InProcessPool()
    toolbox = _make_toolbox()

    with pytest.raises(ValueError, match="positive integer"):
        _ = run_nsga_evolution(
            toolbox,
            cx_pb=0.0,
            mut_pb=0.0,
            generations=2,
            population_size=2,
            start_generation=0,
            pool_factory=_make_pool_factory(pool),
        )

    with pytest.raises(ValueError, match="cannot exceed"):
        _ = run_nsga_evolution(
            toolbox,
            cx_pb=0.0,
            mut_pb=0.0,
            generations=2,
            population_size=2,
            start_generation=4,
            initial_population=_make_valid_batch(2),
            pool_factory=_make_pool_factory(pool),
        )

    with pytest.raises(ValueError, match="cannot be None"):
        _ = run_nsga_evolution(
            toolbox,
            cx_pb=0.0,
            mut_pb=0.0,
            generations=2,
            population_size=2,
            start_generation=2,
            pool_factory=_make_pool_factory(pool),
        )

    with pytest.raises(ValueError, match="does not match"):
        _ = run_nsga_evolution(
            toolbox,
            cx_pb=0.0,
            mut_pb=0.0,
            generations=2,
            population_size=4,
            initial_population=_make_valid_batch(2),
            pool_factory=_make_pool_factory(pool),
        )


@pytest.mark.parametrize("bad_workers", [0, -1])
def test_default_pool_factory_rejects_non_positive_workers(
    bad_workers: int,
) -> None:
    with pytest.raises(ValueError, match="workers"):
        _ = run_nsga_evolution(
            _make_toolbox(),
            cx_pb=0.0,
            mut_pb=0.0,
            generations=0,
            population_size=2,
            workers=bad_workers,
        )


def test_refresh_pool_epoch_regression_raises() -> None:
    pool = _InProcessPool()

    def _regress(
        _generation: int,
        _population: PopulationBatch,
        _hall_of_fame: HallOfFame | None,
    ) -> tuple[int, bool]:
        return 1, True

    with pytest.raises(ValueError, match="regressed"):
        _ = run_nsga_evolution(
            _make_toolbox(),
            cx_pb=0.0,
            mut_pb=0.0,
            generations=1,
            population_size=2,
            initial_pool_epoch=2,
            refresh_pool_epoch=_regress,
            pool_factory=_make_pool_factory(pool),
        )


@pytest.mark.parametrize("bad_next_epoch", [-1, True])
def test_refresh_pool_epoch_invalid_non_negative_int_raises(
    bad_next_epoch: int,
) -> None:
    pool = _InProcessPool()

    def _invalid_epoch(
        _generation: int,
        _population: PopulationBatch,
        _hall_of_fame: HallOfFame | None,
    ) -> tuple[int, bool]:
        return bad_next_epoch, True

    with pytest.raises(ValueError, match="pool_epoch"):
        _ = run_nsga_evolution(
            _make_toolbox(),
            cx_pb=0.0,
            mut_pb=0.0,
            generations=1,
            population_size=2,
            initial_pool_epoch=0,
            refresh_pool_epoch=_invalid_epoch,
            pool_factory=_make_pool_factory(pool),
        )


def test_zero_generations_evaluates_and_records_gen_zero_only() -> None:
    pool = _InProcessPool()
    timer = Timer()
    time_saver = TimeSaver()
    checkpoints: list[tuple[int, int]] = []

    def _checkpoint(
        generation: int,
        _result: TrainingResult,
        epoch: int,
    ) -> None:
        checkpoints.append((generation, epoch))

    result = run_nsga_evolution(
        _make_toolbox(),
        cx_pb=0.0,
        mut_pb=0.0,
        generations=0,
        population_size=3,
        initial_pool_epoch=4,
        training_timer=timer,
        time_saver=time_saver,
        checkpoint_callback=_checkpoint,
        pool_factory=_make_pool_factory(pool),
    )

    assert pool.entered and pool.exited
    assert pool.map_call_sizes == [3]
    assert np.all(result.final_population.fitness_valid)
    assert checkpoints == [(0, 4)]
    assert time_saver.dataframe.height == 0


def test_resume_skips_gen_zero_and_records_resumed_generations() -> None:
    pool = _InProcessPool()
    initial = _make_valid_batch(2, fitness_value=10.0)
    timer = Timer()
    time_saver = TimeSaver()
    checkpoints: list[int] = []

    def _checkpoint(
        generation: int,
        _result: TrainingResult,
        _epoch: int,
    ) -> None:
        checkpoints.append(generation)

    result = run_nsga_evolution(
        _make_toolbox(),
        cx_pb=0.0,
        mut_pb=0.0,
        generations=3,
        population_size=2,
        initial_population=initial,
        start_generation=2,
        training_timer=timer,
        time_saver=time_saver,
        checkpoint_callback=_checkpoint,
        pool_factory=_make_pool_factory(pool),
    )

    assert pool.map_call_sizes == []
    assert checkpoints == [2, 3]
    assert time_saver.dataframe["generation"].to_list() == [2, 3]
    assert result.final_population.size == 2


def test_boundary_resume_runs_no_loop_iterations() -> None:
    pool = _InProcessPool()
    initial = _make_valid_batch(2, fitness_value=5.0)
    checkpoints: list[int] = []

    def _checkpoint(
        generation: int,
        _result: TrainingResult,
        _epoch: int,
    ) -> None:
        checkpoints.append(generation)

    result = run_nsga_evolution(
        _make_toolbox(),
        cx_pb=1.0,
        mut_pb=1.0,
        generations=3,
        population_size=2,
        initial_population=initial,
        start_generation=4,
        checkpoint_callback=_checkpoint,
        pool_factory=_make_pool_factory(pool),
    )

    assert pool.map_call_sizes == []
    assert checkpoints == []
    assert result.final_population is initial


def test_initial_population_is_not_mutated_in_place() -> None:
    pool = _InProcessPool()
    initial = _make_valid_batch(4, gene_size=2, fitness_value=42.0)
    expected_genomes = initial.genomes.copy()
    expected_fitness = initial.fitness_values.copy()
    expected_valid = initial.fitness_valid.copy()

    def _mutate(genomes: GenomeArray) -> None:
        genomes[:] = -999.0

    def _mate(genomes_1: GenomeArray, genomes_2: GenomeArray) -> None:
        genomes_1[:] = 123.0
        genomes_2[:] = -123.0

    toolbox = _make_toolbox()
    toolbox.register("mate_batch", _mate)
    toolbox.register("mutate_batch", _mutate)

    _ = run_nsga_evolution(
        toolbox,
        cx_pb=1.0,
        mut_pb=1.0,
        generations=2,
        population_size=4,
        initial_population=initial,
        pool_factory=_make_pool_factory(pool),
    )

    np.testing.assert_array_equal(initial.genomes, expected_genomes)
    np.testing.assert_array_equal(initial.fitness_values, expected_fitness)
    np.testing.assert_array_equal(initial.fitness_valid, expected_valid)


def test_zero_probabilities_skip_crossover_and_mutation() -> None:
    pool = _InProcessPool()
    mate_calls = count()
    mutate_calls = count()

    def _mate(_genomes_1: GenomeArray, _genomes_2: GenomeArray) -> None:
        _ = next(mate_calls)

    def _mutate(_genomes: GenomeArray) -> None:
        _ = next(mutate_calls)

    toolbox = _make_toolbox()
    toolbox.register("mate_batch", _mate)
    toolbox.register("mutate_batch", _mutate)

    _ = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=0.0,
        generations=2,
        population_size=4,
        pool_factory=_make_pool_factory(pool),
    )

    assert next(mate_calls) == 0
    assert next(mutate_calls) == 0
    assert pool.map_call_sizes == [4]


def test_one_probabilities_apply_to_all_pairs_and_rows_with_odd_pop() -> None:
    pool = _InProcessPool()
    mate_row_counts: list[int] = []
    mutate_row_counts: list[int] = []
    combined_sizes: list[int] = []

    def _mate(genomes_1: GenomeArray, genomes_2: GenomeArray) -> None:
        mate_row_counts.append(genomes_1.shape[0] + genomes_2.shape[0])
        genomes_1[:] += 1.0
        genomes_2[:] += 1.0

    def _mutate(genomes: GenomeArray) -> None:
        mutate_row_counts.append(genomes.shape[0])
        genomes[:] += 0.5

    def _select_survivors(batch: SelectionBatch, k: int) -> IndexArray:
        combined_sizes.append(batch.size)
        return np.arange(k, dtype=np.intp)

    toolbox = _make_toolbox()
    toolbox.register("mate_batch", _mate)
    toolbox.register("mutate_batch", _mutate)
    toolbox.register("select_survivor_indices", _select_survivors)

    _ = run_nsga_evolution(
        toolbox,
        cx_pb=1.0,
        mut_pb=1.0,
        generations=1,
        population_size=5,
        seed=12345,
        pool_factory=_make_pool_factory(pool),
    )

    assert mate_row_counts == [4]
    assert mutate_row_counts == [5]
    assert combined_sizes == [10]
    assert pool.map_call_sizes == [5, 5]


def test_offspring_reevaluation_while_survivors_are_reused() -> None:
    pool = _InProcessPool()

    def _mutate(genomes: GenomeArray) -> None:
        genomes[0, 0] += 10.0

    toolbox = _make_toolbox()
    toolbox.register("mutate_batch", _mutate)

    _ = run_nsga_evolution(
        toolbox,
        cx_pb=0.0,
        mut_pb=1.0,
        generations=1,
        population_size=4,
        seed=42,
        pool_factory=_make_pool_factory(pool),
    )

    assert pool.map_call_sizes == [4, 4]
    assert len(pool.evaluated_tasks) == 8


def test_determinism_across_identical_master_seed_and_seed() -> None:
    pool_a = _InProcessPool()
    pool_b = _InProcessPool()

    result_a = run_nsga_evolution(
        _make_toolbox(),
        cx_pb=0.5,
        mut_pb=0.5,
        generations=2,
        population_size=4,
        seed=np.random.default_rng(777),
        master_seed=888,
        pool_factory=_make_pool_factory(pool_a),
    )
    result_b = run_nsga_evolution(
        _make_toolbox(),
        cx_pb=0.5,
        mut_pb=0.5,
        generations=2,
        population_size=4,
        seed=np.random.default_rng(777),
        master_seed=888,
        pool_factory=_make_pool_factory(pool_b),
    )

    seeds_a = [task.evaluation_seed for task in pool_a.evaluated_tasks]
    seeds_b = [task.evaluation_seed for task in pool_b.evaluated_tasks]
    assert seeds_a == seeds_b
    np.testing.assert_allclose(
        result_a.final_population.genomes,
        result_b.final_population.genomes,
    )
    np.testing.assert_allclose(
        result_a.final_population.fitness_values,
        result_b.final_population.fitness_values,
    )


def test_re_evaluate_interval_and_pool_refresh() -> None:
    pool = _InProcessPool()
    seen_epochs: list[int] = []
    seen_seeds: list[int | object] = []
    contiguous_flags: list[bool] = []

    def _evaluator(task: EvaluationTask) -> tuple[float, ...]:
        seen_epochs.append(task.pool_epoch)
        seen_seeds.append(task.evaluation_seed)
        contiguous_flags.append(
            task.genome.flags.c_contiguous and task.genome.dtype == np.float64
        )
        return (float(np.sum(task.genome)),)

    def _refresh(
        generation: int,
        _population: PopulationBatch,
        _hall_of_fame: HallOfFame | None,
    ) -> tuple[int, bool]:
        if generation == 1:
            return 1, True
        return 1, False

    master_seed = 99
    _ = run_nsga_evolution(
        _make_toolbox(evaluator=_evaluator),
        cx_pb=0.0,
        mut_pb=0.0,
        generations=3,
        population_size=2,
        master_seed=master_seed,
        re_evaluate_interval=2,
        refresh_pool_epoch=_refresh,
        pool_factory=_make_pool_factory(pool),
    )

    assert pool.map_call_sizes == [2, 2, 2]
    assert seen_epochs == [0, 0, 1, 1, 1, 1]
    assert seen_seeds == [
        derive_generation_seed(master_seed, 0),
        derive_generation_seed(master_seed, 0),
        derive_generation_seed(master_seed, 1),
        derive_generation_seed(master_seed, 1),
        derive_generation_seed(master_seed, 2),
        derive_generation_seed(master_seed, 2),
    ]
    assert all(contiguous_flags)


def test_partial_optional_sinks_do_not_crash() -> None:
    pool = _InProcessPool()
    stats = Statistics()
    history_logger = HistoryLogger()
    time_saver = TimeSaver()

    result = run_nsga_evolution(
        _make_toolbox(),
        cx_pb=0.0,
        mut_pb=0.0,
        generations=1,
        population_size=2,
        statistics=stats,
        logbook=None,
        history_logger=history_logger,
        hall_of_fame=None,
        time_saver=time_saver,
        training_timer=None,
        pool_factory=_make_pool_factory(pool),
    )

    assert result.final_population.size == 2
    assert history_logger.dataframe.height == 0
    assert time_saver.dataframe.height == 0


def test_full_sinks_and_checkpoint_snapshots_match_generation() -> None:
    pool = _InProcessPool()
    hall_of_fame = ParetoFront()
    stats = Statistics()
    logbook = Logbook(schema=stats.polars_schema())
    history_logger = HistoryLogger()
    timer = Timer()
    time_saver = TimeSaver()
    snapshots: list[tuple[int, int, int, bool, bool]] = []

    def _refresh(
        generation: int,
        _population: PopulationBatch,
        _hall_of_fame: HallOfFame | None,
    ) -> tuple[int, bool]:
        return generation * 10, True

    def _checkpoint(
        generation: int,
        result_: TrainingResult,
        epoch: int,
    ) -> None:
        logbook_rows = (
            result_.logbook.dataframe.height
            if result_.logbook is not None
            else -1
        )
        snapshots.append(
            (
                generation,
                epoch,
                logbook_rows,
                result_.hall_of_fame is hall_of_fame,
                result_.logbook is logbook,
            )
        )

    result = run_nsga_evolution(
        _make_toolbox(),
        cx_pb=0.0,
        mut_pb=0.0,
        generations=2,
        population_size=2,
        refresh_pool_epoch=_refresh,
        hall_of_fame=hall_of_fame,
        statistics=stats,
        logbook=logbook,
        history_logger=history_logger,
        training_timer=timer,
        time_saver=time_saver,
        checkpoint_callback=_checkpoint,
        pool_factory=_make_pool_factory(pool),
    )

    assert snapshots == [
        (0, 0, 1, True, True),
        (1, 10, 2, True, True),
        (2, 20, 3, True, True),
    ]
    assert result.final_population.size == 2
    assert logbook.dataframe["generation"].to_list() == [0, 1, 2]
    assert history_logger.dataframe["generation"].to_list() == [0, 1, 2]
    assert time_saver.dataframe["generation"].to_list() == [1, 2]


def test_pool_exits_when_evaluator_raises() -> None:
    pool = _InProcessPool()

    def _boom(_task: EvaluationTask) -> tuple[float, ...]:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _ = run_nsga_evolution(
            _make_toolbox(evaluator=_boom),
            cx_pb=0.0,
            mut_pb=0.0,
            generations=1,
            population_size=2,
            pool_factory=_make_pool_factory(pool),
        )

    assert pool.entered and pool.exited
    assert isinstance(pool.exit_exception, RuntimeError)


@pytest.mark.slow
def test_real_process_pool_smoke() -> None:
    result = run_nsga_evolution(
        _make_toolbox(evaluator=_sum_genome_evaluator),
        cx_pb=0.0,
        mut_pb=0.0,
        generations=1,
        population_size=2,
        workers=1,
    )

    assert result.final_population.size == 2
    assert np.all(result.final_population.fitness_valid)

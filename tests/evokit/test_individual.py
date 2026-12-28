from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.evokit import (
    DYNAMIC_INDIVIDUAL_PREFIX,
    Fitness,
    Individual,
    clear_fitness_cache,
    clear_individual_cache,
    get_fitness_class,
    get_individual_class,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from asian_asteroid_destroyers.evokit import Gene


@pytest.fixture(autouse=True)
def _reset_individual_cache() -> Iterator[None]:
    clear_fitness_cache()
    clear_individual_cache()
    yield
    clear_fitness_cache()
    clear_individual_cache()


class TestIndividual:
    def test_default_init_creates_empty_individual_with_fitness_instance(
        self,
    ) -> None:
        individual = Individual()

        assert list(individual) == []
        assert len(individual) == 0
        assert isinstance(individual.fitness, Fitness)

    @pytest.mark.parametrize(
        ("genes", "expected"),
        [
            ([], []),
            ([0.25, -0.5, 1.0], [0.25, -0.5, 1.0]),
            ((0.1, 0.2), [0.1, 0.2]),
            ((x * 0.5 for x in range(4)), [0.0, 0.5, 1.0, 1.5]),
        ],
    )
    def test_init_from_iterables(
        self,
        genes: Iterable[Gene],
        expected: list[Gene],
    ) -> None:
        individual = Individual(genes)

        assert individual == expected
        assert isinstance(individual, list)
        assert isinstance(individual.fitness, Fitness)

    def test_behaves_as_mutable_gene_sequence(self) -> None:
        individual = Individual([1.0, 2.0])
        individual.append(3.0)
        individual[0] = -1.0

        assert individual == [-1.0, 2.0, 3.0]
        assert individual[1:] == [2.0, 3.0]

    def test_slots_restrict_undeclared_instance_attributes(self) -> None:
        individual = Individual()

        with pytest.raises(AttributeError):
            setattr(individual, "undeclared_attr", 123)


class TestGetIndividualClass:
    @pytest.mark.parametrize(
        "weights",
        [
            (1.0,),
            (1.0, -1.0),
            (0.0, -0.0, 0.125, -2.5),
        ],
    )
    def test_creates_subclass_with_expected_metadata_and_fitness(
        self,
        weights: tuple[float, ...],
    ) -> None:
        dynamic_class = get_individual_class(weights)
        main_module = sys.modules.get("__main__")

        assert issubclass(dynamic_class, Individual)
        assert dynamic_class.__name__.startswith(DYNAMIC_INDIVIDUAL_PREFIX)
        assert dynamic_class.__module__ == "__main__"
        assert main_module is not None
        assert (
            getattr(main_module, dynamic_class.__name__, None) is dynamic_class
        )

        first = dynamic_class([0.5, -0.25])
        second = dynamic_class([0.5, -0.25])

        assert list(first) == [0.5, -0.25]
        assert isinstance(first, Individual)
        assert isinstance(first.fitness, dynamic_class.fitness_type)
        assert first.fitness is not second.fitness

    def test_dynamic_instance_default_init_is_empty(self) -> None:
        dynamic_class = get_individual_class((1.0, -1.0))
        instance = dynamic_class()

        assert list(instance) == []
        assert isinstance(instance.fitness, dynamic_class.fitness_type)

    @pytest.mark.parametrize("invalid_weights", [(), (math.nan,)])
    def test_invalid_weights_raise_value_error(
        self,
        invalid_weights: tuple[float, ...],
    ) -> None:
        with pytest.raises(ValueError):
            _ = get_individual_class(invalid_weights)

    def test_replaces_cached_class_when_fitness_type_is_stale(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        weights = (1.0, -1.0)
        original_class = get_individual_class(weights)
        original_fitness_type = get_fitness_class(weights)

        class ReplacementFitness(Fitness):
            pass

        ReplacementFitness.weights = weights
        replacement_fitness_type = ReplacementFitness

        def replacement_get_fitness_class(
            _weights: tuple[float, ...],
        ) -> type[Fitness]:
            return replacement_fitness_type

        monkeypatch.setattr(
            "asian_asteroid_destroyers.evokit.individual.get_fitness_class",
            replacement_get_fitness_class,
        )

        refreshed_class = get_individual_class(weights)

        assert refreshed_class is not original_class
        assert refreshed_class.fitness_type is replacement_fitness_type
        assert original_class.fitness_type is original_fitness_type

        instance = refreshed_class([0.25, 0.75])
        assert isinstance(instance.fitness, replacement_fitness_type)

        main_module = sys.modules.get("__main__")
        assert main_module is not None
        assert (
            getattr(main_module, refreshed_class.__name__, None)
            is refreshed_class
        )


class TestCacheLifecycle:
    def test_repeated_calls_with_same_weights_return_same_class(self) -> None:
        first_class = get_individual_class((1.0, -1.0))
        second_class = get_individual_class((1.0, -1.0))

        assert first_class is second_class

    def test_multiple_distinct_dynamic_classes_coexist_and_clear_together(
        self,
    ) -> None:
        class_a = get_individual_class((1.0,))
        class_b = get_individual_class((1.0, -1.0))
        main_module = sys.modules.get("__main__")
        assert main_module is not None

        assert class_a is not class_b
        assert class_a.__name__ != class_b.__name__

        clear_individual_cache()

        assert not hasattr(main_module, class_a.__name__)
        assert not hasattr(main_module, class_b.__name__)

    def test_clear_individual_cache_is_idempotent_and_recreates_class(
        self,
    ) -> None:
        weights = (1.0, 0.5)
        first_class = get_individual_class(weights)
        class_name = first_class.__name__
        main_module = sys.modules.get("__main__")
        assert main_module is not None

        clear_individual_cache()
        clear_individual_cache()

        assert not hasattr(main_module, class_name)

        recreated_class = get_individual_class(weights)
        assert recreated_class is not first_class
        assert getattr(main_module, class_name, None) is recreated_class

    @pytest.mark.parametrize("mode", ["missing", "replaced", "module_mutated"])
    def test_get_individual_class_heals_main_binding_on_cache_hit(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mode: str,
    ) -> None:
        weights = (1.0, -1.0)
        individual_class = get_individual_class(weights)
        main_module = sys.modules.get("__main__")
        assert main_module is not None

        if mode == "missing":
            delattr(main_module, individual_class.__name__)
            assert not hasattr(main_module, individual_class.__name__)
        elif mode == "replaced":
            monkeypatch.setattr(
                main_module,
                individual_class.__name__,
                object(),
            )
        else:
            setattr(individual_class, "__module__", "other.module")

        healed = get_individual_class(weights)
        assert healed is individual_class
        assert healed.__module__ == "__main__"
        assert (
            getattr(main_module, individual_class.__name__, None)
            is individual_class
        )

    def test_missing_main_module_is_handled_gracefully(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        weights = (1.0, -1.0)
        monkeypatch.delitem(sys.modules, "__main__", raising=False)

        dynamic_class = get_individual_class(weights)
        assert dynamic_class.__module__ == "__main__"
        assert get_individual_class(weights) is dynamic_class

        clear_individual_cache()
        assert get_individual_class(weights) is not dynamic_class

    def test_clear_fitness_cache_teardown_hook_clears_individual_cache(
        self,
    ) -> None:
        weights = (1.0, -1.0)
        first_class = get_individual_class(weights)
        main_module = sys.modules.get("__main__")
        assert main_module is not None

        clear_fitness_cache()

        assert not hasattr(main_module, first_class.__name__)
        assert get_individual_class(weights) is not first_class

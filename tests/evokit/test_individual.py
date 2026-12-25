from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.evokit import (
    DYNAMIC_INDIVIDUAL_PREFIX,
    Fitness,
    Individual,
    clear_individual_cache,
    get_individual_class,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from asian_asteroid_destroyers.evokit import Gene


@pytest.fixture(autouse=True)
def _reset_individual_cache() -> Iterator[None]:
    clear_individual_cache()
    yield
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
        main_module = sys.modules["__main__"]

        assert issubclass(dynamic_class, Individual)
        assert dynamic_class.__name__.startswith(DYNAMIC_INDIVIDUAL_PREFIX)
        assert dynamic_class.__module__ == "__main__"
        assert (
            getattr(main_module, dynamic_class.__name__, None) is dynamic_class
        )

        instance = dynamic_class([0.5, -0.25])
        assert list(instance) == [0.5, -0.25]
        assert isinstance(instance, Individual)
        assert isinstance(instance.fitness, dynamic_class.fitness_type)

    def test_dynamic_instance_default_init_is_empty(self) -> None:
        dynamic_class = get_individual_class((1.0, -1.0))
        instance = dynamic_class()

        assert list(instance) == []
        assert isinstance(instance.fitness, dynamic_class.fitness_type)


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
        main_module = sys.modules["__main__"]

        assert class_a is not class_b
        assert class_a.__name__ != class_b.__name__
        assert getattr(main_module, class_a.__name__, None) is class_a
        assert getattr(main_module, class_b.__name__, None) is class_b

        clear_individual_cache()

        assert not hasattr(main_module, class_a.__name__)
        assert not hasattr(main_module, class_b.__name__)

    def test_clear_individual_cache_removes_main_attr_and_recreates_class(
        self,
    ) -> None:
        weights = (1.0, 0.5)
        first_class = get_individual_class(weights)
        class_name = first_class.__name__
        main_module = sys.modules["__main__"]

        assert hasattr(main_module, class_name)

        clear_individual_cache()

        assert not hasattr(main_module, class_name)

        recreated_class = get_individual_class(weights)
        assert recreated_class is not first_class
        assert getattr(main_module, class_name, None) is recreated_class

    def test_get_individual_class_heals_missing_main_attribute_on_cache_hit(
        self,
    ) -> None:
        weights = (1.0, -1.0)
        individual_class = get_individual_class(weights)
        main_module = sys.modules["__main__"]

        delattr(main_module, individual_class.__name__)
        assert not hasattr(main_module, individual_class.__name__)

        healed = get_individual_class(weights)
        assert healed is individual_class
        assert (
            getattr(main_module, individual_class.__name__, None)
            is individual_class
        )

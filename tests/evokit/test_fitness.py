from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.evokit import (
    DYNAMIC_FITNESS_PREFIX,
    Fitness,
    clear_fitness_cache,
    clear_fitness_cache_teardown_hooks,
    clear_individual_cache,
    get_fitness_class,
    register_fitness_cache_teardown_hook,
    unregister_fitness_cache_teardown_hook,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _reset_fitness_cache() -> Iterator[None]:
    clear_fitness_cache()
    yield
    clear_fitness_cache()


@pytest.fixture
def _isolate_teardown_hooks() -> Iterator[None]:
    clear_fitness_cache_teardown_hooks()
    try:
        yield
    finally:
        clear_fitness_cache_teardown_hooks()
        register_fitness_cache_teardown_hook(clear_individual_cache)


class TestFitness:
    def test_default_construction_is_uninitialized_and_invalid(self) -> None:
        fitness = Fitness()

        assert fitness.weights == ()
        assert fitness.values is None
        assert fitness.valid is False

    def test_nullary_weights_allow_empty_tuple_values(self) -> None:
        fitness = Fitness(())

        assert fitness.values == ()
        assert fitness.valid is True

    def test_nullary_weights_reject_non_empty_values(self) -> None:
        with pytest.raises(ValueError, match="Mismatched dimensions"):
            _ = Fitness((1.0,))

    def test_assigning_and_updating_values_for_dynamic_fitness(self) -> None:
        fitness_class = get_fitness_class((1.0, -0.5))
        fitness = fitness_class((2.5, -1.25))

        assert fitness.values == (2.5, -1.25)
        assert isinstance(fitness.values, tuple)
        assert fitness.valid is True

        fitness.values = (0.0, 3.0)
        assert fitness.values == (0.0, 3.0)
        assert fitness.valid is True

    def test_setting_values_to_none_clears_values_and_invalidates(
        self,
    ) -> None:
        fitness_class = get_fitness_class((1.0, 1.0))
        fitness = fitness_class((1.0, 2.0))
        assert fitness.valid is True

        fitness.values = None
        assert fitness.values is None
        assert fitness.valid is False

    def test_invalidate_resets_values_and_marks_invalid(self) -> None:
        fitness_class = get_fitness_class((-1.0, 2.0))
        fitness = fitness_class((4.0, 0.5))
        assert fitness.valid is True

        fitness.invalidate()
        assert fitness.values is None
        assert fitness.valid is False

    @pytest.mark.parametrize(
        "bad_values",
        [
            (),
            (1.0,),
            (1.0, 2.0, 3.0),
        ],
    )
    def test_mismatched_dimensions_raise_and_preserve_prior_values(
        self,
        bad_values: tuple[float, ...],
    ) -> None:
        fitness_class = get_fitness_class((1.0, -1.0))
        fitness = fitness_class((3.0, 4.0))

        with pytest.raises(ValueError, match="Mismatched dimensions"):
            fitness.values = bad_values

        assert fitness.values == (3.0, 4.0)
        assert fitness.valid is True

    @pytest.mark.parametrize(
        "non_finite_values",
        [
            (math.inf, 1.0),
            (1.0, -math.inf),
            (math.nan, 0.0),
            (0.0, math.nan),
        ],
    )
    def test_non_finite_values_raise_and_preserve_prior_values(
        self,
        non_finite_values: tuple[float, float],
    ) -> None:
        fitness_class = get_fitness_class((1.0, 1.0))
        fitness = fitness_class((1.0, 2.0))

        with pytest.raises(ValueError, match="finite numbers"):
            fitness.values = non_finite_values

        assert fitness.values == (1.0, 2.0)
        assert fitness.valid is True

    @pytest.mark.parametrize(
        "edge_values",
        [
            (0.0, -0.0),
            (-0.0, sys.float_info.min),
            (sys.float_info.max, -sys.float_info.max),
            (sys.float_info.epsilon, -sys.float_info.epsilon),
        ],
    )
    def test_boundary_finite_values_are_accepted(
        self,
        edge_values: tuple[float, float],
    ) -> None:
        fitness_class = get_fitness_class((1.0, -1.0))
        fitness = fitness_class(edge_values)

        assert fitness.values == edge_values
        assert fitness.valid is True

    def test_repr_reflects_class_weights_and_values(self) -> None:
        fitness_class = get_fitness_class((1.0, -1.0))
        fitness = fitness_class()
        assert repr(fitness) == (
            f"{fitness_class.__name__}(weights=(1.0, -1.0), values=None)"
        )

        fitness.values = (10.0, -2.5)
        assert repr(fitness) == (
            f"{fitness_class.__name__}"
            + "(weights=(1.0, -1.0), values=(10.0, -2.5))"
        )

        fitness.invalidate()
        assert repr(fitness) == (
            f"{fitness_class.__name__}(weights=(1.0, -1.0), values=None)"
        )


class TestGetFitnessClassAndCache:
    def test_creates_subclass_with_expected_metadata_and_main_registration(
        self,
    ) -> None:
        weights = (1.0, -0.5, 2.0)
        fitness_class = get_fitness_class(weights)

        assert issubclass(fitness_class, Fitness)
        assert fitness_class.weights == weights
        assert fitness_class.__name__.startswith(DYNAMIC_FITNESS_PREFIX)
        assert fitness_class.__module__ == "__main__"
        assert (
            getattr(sys.modules["__main__"], fitness_class.__name__)
            is fitness_class
        )

        instance = fitness_class()
        assert isinstance(instance, Fitness)
        assert instance.weights == weights
        assert instance.values is None
        assert instance.valid is False

    def test_repeated_calls_with_same_weights_return_cached_class(
        self,
    ) -> None:
        weights = (1.0, -1.0)
        first = get_fitness_class(weights)
        second = get_fitness_class(weights)

        assert first is second

    @pytest.mark.parametrize(
        ("weights_a", "weights_b"),
        [
            ((1.0, -1.0), (-1.0, 1.0)),
            ((1.0,), (1.0, 1.0)),
            ((0.5, 0.25), (0.5, 0.5)),
        ],
    )
    def test_distinct_weights_produce_distinct_classes(
        self,
        weights_a: tuple[float, ...],
        weights_b: tuple[float, ...],
    ) -> None:
        class_a = get_fitness_class(weights_a)
        class_b = get_fitness_class(weights_b)

        assert class_a is not class_b
        assert class_a.weights == weights_a
        assert class_b.weights == weights_b

    def test_empty_weights_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            _ = get_fitness_class(())

    @pytest.mark.parametrize(
        "bad_weights",
        [
            (math.inf,),
            (-math.inf,),
            (math.nan,),
            (1.0, math.nan),
        ],
    )
    def test_non_finite_weights_raise_value_error(
        self,
        bad_weights: tuple[float, ...],
    ) -> None:
        with pytest.raises(ValueError, match="finite numbers"):
            _ = get_fitness_class(bad_weights)

    def test_clear_fitness_cache_removes_dynamic_classes_and_main_attrs(
        self,
    ) -> None:
        weights = (1.0, -1.0)
        first_class = get_fitness_class(weights)
        class_name = first_class.__name__
        main_module = sys.modules["__main__"]

        assert hasattr(main_module, class_name)

        clear_fitness_cache()

        assert not hasattr(main_module, class_name)

        second_class = get_fitness_class(weights)
        assert second_class is not first_class
        assert hasattr(main_module, class_name)

    def test_clear_fitness_cache_is_safe_when_empty(self) -> None:
        clear_fitness_cache()
        clear_fitness_cache()

    @pytest.mark.parametrize("mode", ["missing", "replaced"])
    def test_get_fitness_class_heals_main_attribute_on_cache_hit(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mode: str,
    ) -> None:
        weights = (1.0, -1.0)
        fitness_class = get_fitness_class(weights)
        main_module = sys.modules["__main__"]

        if mode == "missing":
            delattr(main_module, fitness_class.__name__)
            assert not hasattr(main_module, fitness_class.__name__)
        else:
            monkeypatch.setattr(main_module, fitness_class.__name__, object())

        healed = get_fitness_class(weights)
        assert healed is fitness_class
        assert (
            getattr(main_module, fitness_class.__name__, None) is fitness_class
        )

    def test_missing_main_module_is_handled_gracefully(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        weights = (1.0, -1.0)
        monkeypatch.delitem(sys.modules, "__main__", raising=False)

        fitness_class = get_fitness_class(weights)
        assert fitness_class.weights == weights
        assert fitness_class.__module__ == "__main__"

        clear_fitness_cache()
        assert get_fitness_class(weights) is not fitness_class


@pytest.mark.usefixtures("_isolate_teardown_hooks")
class TestFitnessCacheTeardownHooks:
    def test_registered_hook_runs_on_clear_fitness_cache(self) -> None:
        events: list[str] = []

        def hook() -> None:
            events.append("cleared")

        register_fitness_cache_teardown_hook(hook)
        _ = get_fitness_class((1.0, -1.0))

        clear_fitness_cache()
        assert events == ["cleared"]

    def test_duplicate_hook_registration_is_idempotent(self) -> None:
        calls: int = 0

        def hook() -> None:
            nonlocal calls
            calls += 1

        register_fitness_cache_teardown_hook(hook)
        register_fitness_cache_teardown_hook(hook)

        clear_fitness_cache()
        assert calls == 1

    def test_multiple_hooks_execute_in_registration_order(self) -> None:
        order: list[str] = []

        def first() -> None:
            order.append("first")

        def second() -> None:
            order.append("second")

        register_fitness_cache_teardown_hook(first)
        register_fitness_cache_teardown_hook(second)

        clear_fitness_cache()
        assert order == ["first", "second"]

    def test_unregister_hook_returns_bool_and_stops_execution(self) -> None:
        calls = 0

        def hook() -> None:
            nonlocal calls
            calls += 1

        assert unregister_fitness_cache_teardown_hook(hook) is False

        register_fitness_cache_teardown_hook(hook)
        assert unregister_fitness_cache_teardown_hook(hook) is True
        assert unregister_fitness_cache_teardown_hook(hook) is False

        clear_fitness_cache()
        assert calls == 0

    def test_clear_hooks_removes_all_registered_hooks(self) -> None:
        calls = 0

        def hook_a() -> None:
            nonlocal calls
            calls += 1

        def hook_b() -> None:
            nonlocal calls
            calls += 1

        register_fitness_cache_teardown_hook(hook_a)
        register_fitness_cache_teardown_hook(hook_b)

        clear_fitness_cache_teardown_hooks()
        clear_fitness_cache()

        assert calls == 0

    def test_failing_hook_propagates_after_fitness_cache_is_cleared(
        self,
    ) -> None:
        weights = (1.0, -1.0)
        fitness_class = get_fitness_class(weights)
        class_name = fitness_class.__name__
        main_module = sys.modules["__main__"]
        after_calls = 0

        def failing_hook() -> None:
            raise RuntimeError("teardown boom")

        def after_hook() -> None:
            nonlocal after_calls
            after_calls += 1

        register_fitness_cache_teardown_hook(failing_hook)
        register_fitness_cache_teardown_hook(after_hook)

        with pytest.raises(RuntimeError, match="teardown boom"):
            clear_fitness_cache()

        assert not hasattr(main_module, class_name)
        assert after_calls == 0
        assert get_fitness_class(weights) is not fitness_class

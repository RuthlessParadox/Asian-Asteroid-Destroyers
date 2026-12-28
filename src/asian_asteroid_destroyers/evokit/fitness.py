from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING, cast

from typing_extensions import override

from .cache_teardown import clear_dynamic_namespace_cache
from .weight_codec import get_clean_weight_string

if TYPE_CHECKING:
    from collections.abc import Callable

DYNAMIC_FITNESS_PREFIX = "DynamicFitness_"


class Fitness:
    __slots__: tuple[str, ...] = ("_values",)
    weights: tuple[float, ...] = ()
    _values: tuple[float, ...] | None

    def __init__(self, values: tuple[float, ...] | None = None) -> None:
        self._values = None
        if values is not None:
            self.values = values

    @property
    def values(self) -> tuple[float, ...] | None:
        return self._values

    @values.setter
    def values(self, new_values: tuple[float, ...] | None) -> None:
        if new_values is None:
            self._values = None
            return

        expected_length = len(self.weights)
        if len(new_values) != expected_length:
            raise ValueError(
                f"Mismatched dimensions: Assigned {len(new_values)} values, "
                + f"but fitness weights expect {expected_length}."
            )

        if any(not math.isfinite(value) for value in new_values):
            raise ValueError(
                "Fitness values must be finite numbers (no NaN or inf)."
            )

        self._values = tuple(new_values)

    def invalidate(self) -> None:
        self._values = None

    @property
    def valid(self) -> bool:
        return self._values is not None and len(self._values) == len(
            self.weights
        )

    @override
    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(weights={self.weights!r}, "
            + f"values={self._values!r})"
        )


_FITNESS_CLASS_CACHE: dict[tuple[float, ...], type[Fitness]] = {}
_FITNESS_TEARDOWN_HOOKS: list[Callable[[], None]] = []


def register_fitness_cache_teardown_hook(hook: Callable[[], None]) -> None:
    if hook not in _FITNESS_TEARDOWN_HOOKS:
        _FITNESS_TEARDOWN_HOOKS.append(hook)


def unregister_fitness_cache_teardown_hook(hook: Callable[[], None]) -> bool:
    try:
        _FITNESS_TEARDOWN_HOOKS.remove(hook)
    except ValueError:
        return False
    return True


def clear_fitness_cache_teardown_hooks() -> None:
    _FITNESS_TEARDOWN_HOOKS.clear()


def _ensure_main_binding(
    class_name: str,
    fitness_class: type[Fitness],
) -> None:
    fitness_class.__module__ = "__main__"
    main_module = sys.modules.get("__main__")
    if main_module is None:
        return
    if getattr(main_module, class_name, None) is not fitness_class:
        setattr(main_module, class_name, fitness_class)


def get_fitness_class(weights: tuple[float, ...]) -> type[Fitness]:
    if not weights:
        raise ValueError("Fitness weights must be non-empty.")
    if any(not math.isfinite(weight) for weight in weights):
        raise ValueError(
            "Fitness weights must be finite numbers (e.g., 1.0, -1.0)."
        )

    clean_weight_string = get_clean_weight_string(weights)
    class_name = f"{DYNAMIC_FITNESS_PREFIX}{clean_weight_string}"

    cached = _FITNESS_CLASS_CACHE.get(weights)
    if cached is not None:
        _ensure_main_binding(class_name, cached)
        return cached

    new_class = cast(
        type[Fitness],
        type(class_name, (Fitness,), {"weights": weights}),
    )
    _ensure_main_binding(class_name, new_class)
    _FITNESS_CLASS_CACHE[weights] = new_class
    return new_class


def clear_fitness_cache() -> None:
    generic_cache = cast(
        dict[tuple[float, ...], type[object]],
        _FITNESS_CLASS_CACHE,
    )
    hooks = list(_FITNESS_TEARDOWN_HOOKS)

    def _run_hooks() -> None:
        for hook in hooks:
            hook()

    clear_dynamic_namespace_cache(
        generic_cache,
        DYNAMIC_FITNESS_PREFIX,
        on_clear=_run_hooks,
    )

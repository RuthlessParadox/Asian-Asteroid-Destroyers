from __future__ import annotations

import sys
from typing import TYPE_CHECKING, cast

from .cache_teardown import clear_dynamic_namespace_cache
from .fitness import (
    Fitness,
    get_fitness_class,
    register_fitness_cache_teardown_hook,
)
from .weight_codec import get_clean_weight_string

if TYPE_CHECKING:
    from collections.abc import Iterable

DYNAMIC_INDIVIDUAL_PREFIX = "DynamicIndividual_"
Gene = float


class Individual(list[Gene]):
    __slots__: tuple[str, ...] = ("fitness", "fitness_type")
    fitness: Fitness
    fitness_type: type[Fitness]

    def __init__(self, iterable: Iterable[Gene] | None = None) -> None:
        if iterable is not None:
            super().__init__(iterable)
        else:
            super().__init__()
        if not hasattr(self, "fitness"):
            self.fitness = Fitness()


_INDIVIDUAL_CLASS_CACHE: dict[tuple[float, ...], type[Individual]] = {}


def _ensure_individual_main_binding(
    class_name: str,
    individual_class: type[Individual],
) -> None:
    main_module = sys.modules.get("__main__")
    if main_module is None:
        return
    if getattr(main_module, class_name, None) is not individual_class:
        setattr(main_module, class_name, individual_class)
    individual_class.__module__ = "__main__"


def _dynamic_individual_init(
    self: Individual,
    iterable: Iterable[Gene] | None = None,
) -> None:
    super(Individual, self).__init__(iterable or [])
    self.fitness = self.fitness_type()


def get_individual_class(weights: tuple[float, ...]) -> type[Individual]:
    fitness_class = get_fitness_class(weights)
    clean_weight_string = get_clean_weight_string(weights)
    class_name = f"{DYNAMIC_INDIVIDUAL_PREFIX}{clean_weight_string}"

    cached = _INDIVIDUAL_CLASS_CACHE.get(weights)
    if cached is not None and cached.fitness_type is fitness_class:
        _ensure_individual_main_binding(class_name, cached)
        return cached

    class_dict = {
        "__init__": _dynamic_individual_init,
        "fitness_type": fitness_class,
    }
    new_class = cast(
        type[Individual],
        type(class_name, (Individual,), class_dict),
    )
    _ensure_individual_main_binding(class_name, new_class)
    _INDIVIDUAL_CLASS_CACHE[weights] = new_class
    return new_class


def clear_individual_cache() -> None:
    generic_cache = cast(
        dict[tuple[float, ...], type[object]],
        _INDIVIDUAL_CLASS_CACHE,
    )
    clear_dynamic_namespace_cache(generic_cache, DYNAMIC_INDIVIDUAL_PREFIX)


register_fitness_cache_teardown_hook(clear_individual_cache)

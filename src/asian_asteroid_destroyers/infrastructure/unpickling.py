from __future__ import annotations

import pickle
import sys
from typing import TYPE_CHECKING

from typing_extensions import override

from asian_asteroid_destroyers.evokit import (
    DYNAMIC_FITNESS_PREFIX,
    DYNAMIC_INDIVIDUAL_PREFIX,
    get_fitness_class,
    get_individual_class,
    reconstruct_weights,
)

if TYPE_CHECKING:
    from asian_asteroid_destroyers.evokit import Fitness, Individual


class MainHydratingUnpickler(pickle.Unpickler):
    @override
    def find_class(self, module: str, name: str) -> object:
        if module == "__main__":
            main_module = sys.modules.get("__main__")
            if main_module is not None and not hasattr(main_module, name):
                hydrated = self._hydrate_if_dynamic(name)
                if hydrated is not None:
                    return hydrated

        return super().find_class(module, name)  # pyright: ignore[reportAny]

    @staticmethod
    def _hydrate_if_dynamic(name: str) -> type[Individual | Fitness] | None:
        try:
            if name.startswith(DYNAMIC_INDIVIDUAL_PREFIX):
                weights = reconstruct_weights(name, DYNAMIC_INDIVIDUAL_PREFIX)
                return get_individual_class(weights)

            if name.startswith(DYNAMIC_FITNESS_PREFIX):
                weights = reconstruct_weights(name, DYNAMIC_FITNESS_PREFIX)
                return get_fitness_class(weights)
        except (ValueError, TypeError) as exception:
            message = f"Failed to hydrate dynamic class {name!r} from __main__"
            raise pickle.UnpicklingError(message) from exception

        return None

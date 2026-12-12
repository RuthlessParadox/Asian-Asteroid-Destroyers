import pickle
import sys

from typing_extensions import override

from asian_asteroid_destroyers.evokit import (
    DYNAMIC_FITNESS_PREFIX,
    DYNAMIC_INDIVIDUAL_PREFIX,
    get_fitness_class,
    get_individual_class,
    reconstruct_weights,
)


class MainHydratingUnpickler(pickle.Unpickler):
    @override
    def find_class(self, module: str, name: str) -> object:
        if module == "__main__":
            main_module = sys.modules["__main__"]
            if not hasattr(main_module, name):
                if name.startswith(DYNAMIC_INDIVIDUAL_PREFIX):
                    weights = reconstruct_weights(
                        name,
                        DYNAMIC_INDIVIDUAL_PREFIX,
                    )
                    _ = get_individual_class(weights)

                elif name.startswith(DYNAMIC_FITNESS_PREFIX):
                    weights = reconstruct_weights(name, DYNAMIC_FITNESS_PREFIX)
                    _ = get_fitness_class(weights)

        return super().find_class(module, name)  # pyright: ignore[reportAny]

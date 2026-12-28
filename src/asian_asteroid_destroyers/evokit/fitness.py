import math

from typing_extensions import override


def _validate_weights(weights: tuple[float, ...]) -> tuple[float, ...]:
    if not weights:
        raise ValueError("Fitness weights must be non-empty.")
    if any(not math.isfinite(weight) for weight in weights):
        raise ValueError(
            "Fitness weights must be finite numbers (e.g., 1.0, -1.0)."
        )
    return tuple(weights)


class Fitness:
    __slots__: tuple[str, ...] = ("_weights", "_values")

    _weights: tuple[float, ...]
    _values: tuple[float, ...] | None

    def __init__(
        self,
        weights: tuple[float, ...],
        values: tuple[float, ...] | None = None,
    ) -> None:
        self._weights = _validate_weights(weights)
        self._values = None
        if values is not None:
            self.values = values

    @property
    def weights(self) -> tuple[float, ...]:
        return self._weights

    @property
    def values(self) -> tuple[float, ...] | None:
        return self._values

    @values.setter
    def values(self, new_values: tuple[float, ...] | None) -> None:
        if new_values is None:
            self._values = None
            return

        expected_length = len(self._weights)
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

    @property
    def valid(self) -> bool:
        return self._values is not None and len(self._values) == len(
            self._weights
        )

    def invalidate(self) -> None:
        self._values = None

    @override
    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(weights={self._weights!r}, "
            + f"values={self._values!r})"
        )

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


def validate_weights(weights: Iterable[float]) -> tuple[float, ...]:
    resolved = tuple(weights)
    if not resolved:
        raise ValueError("Fitness weights must be non-empty.")
    if any(not math.isfinite(weight) for weight in resolved):
        raise ValueError(
            "Fitness weights must be finite numbers (e.g., 1.0, -1.0)."
        )
    if any(weight == 0.0 for weight in resolved):
        raise ValueError("Fitness weights must be non-zero.")
    return resolved

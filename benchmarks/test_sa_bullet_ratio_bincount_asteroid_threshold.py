from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
import pytest

if TYPE_CHECKING:
    import numpy.typing as npt
    from pytest_benchmark.fixture import BenchmarkFixture

_WEIGHTS: Final[tuple[int, int, int, int]] = (1, 4, 13, 40)
_BATCH_TICKS: Final[int] = 64
_ASTEROID_COUNTS: Final[tuple[int, ...]] = (
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
)


def _ratio_loop(
    sizes: npt.NDArray[np.int8],
    bullets: int,
    weight_1: int,
    weight_2: int,
    weight_3: int,
    weight_4: int,
) -> float:
    count_1 = count_2 = count_3 = count_4 = 0
    for size in sizes.tolist():  # pyright: ignore[reportAny]
        size: int
        if size == 1:
            count_1 += 1
        elif size == 2:
            count_2 += 1
        elif size == 3:
            count_3 += 1
        elif size == 4:
            count_4 += 1
    shots = (
        count_1 * weight_1
        + count_2 * weight_2
        + count_3 * weight_3
        + count_4 * weight_4
    )
    return bullets / shots


def _ratio_bincount(
    sizes: npt.NDArray[np.int8],
    bullets: int,
    weight_1: int,
    weight_2: int,
    weight_3: int,
    weight_4: int,
) -> float:
    counts = np.bincount(sizes, minlength=5)
    shots = (
        counts.item(1) * weight_1
        + counts.item(2) * weight_2
        + counts.item(3) * weight_3
        + counts.item(4) * weight_4
    )
    return bullets / shots


@pytest.mark.benchmark(disable_gc=True)
@pytest.mark.parametrize("count", _ASTEROID_COUNTS)
@pytest.mark.parametrize("implementation", ["loop", "bincount"])
def test_bullet_ratio_impl(
    benchmark: BenchmarkFixture,
    count: int,
    implementation: str,
) -> None:
    rng = np.random.default_rng(0)
    batch = [
        rng.integers(1, 5, size=count, dtype=np.int8)
        for _ in range(_BATCH_TICKS)
    ]
    weight_1, weight_2, weight_3, weight_4 = _WEIGHTS
    match implementation:
        case "loop":
            function = _ratio_loop
        case "bincount":
            function = _ratio_bincount
        case _:
            raise ValueError(f"Unknown implementation: {implementation}")

    def run_batch() -> float:
        total = 0.0
        for sizes in batch:
            total += function(
                sizes,
                100,
                weight_1,
                weight_2,
                weight_3,
                weight_4,
            )
        return total

    result: float = (  # pyright: ignore[reportUnknownVariableType]
        benchmark.pedantic(  # pyright: ignore[reportUnknownMemberType]
            run_batch,
            warmup_rounds=10,
            rounds=200,
            iterations=100,
        )
    )
    assert result > 0.0

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    import numpy.typing as npt
    from pytest_benchmark.fixture import BenchmarkFixture

_WEIGHTS: tuple[int, int, int, int, int] = (0, 1, 4, 13, 40)


def _ratio_loop(sizes: npt.NDArray[np.int8], bullets: int) -> float:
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
        count_1 * _WEIGHTS[1]
        + count_2 * _WEIGHTS[2]
        + count_3 * _WEIGHTS[3]
        + count_4 * _WEIGHTS[4]
    )
    return bullets / shots


def _ratio_bincount(sizes: npt.NDArray[np.int8], bullets: int) -> float:
    counts = np.bincount(sizes, minlength=5)
    shots = (
        counts.item(1) * _WEIGHTS[1]
        + counts.item(2) * _WEIGHTS[2]
        + counts.item(3) * _WEIGHTS[3]
        + counts.item(4) * _WEIGHTS[4]
    )
    return bullets / shots


@pytest.mark.benchmark(disable_gc=True)
@pytest.mark.parametrize("count", list(range(12, 25)))
@pytest.mark.parametrize("implementation", ["loop", "bincount"])
def test_bullet_ratio_impl(
    benchmark: BenchmarkFixture,
    count: int,
    implementation: str,
) -> None:
    rng = np.random.default_rng(0)
    batch = [rng.integers(1, 5, size=count, dtype=np.int8) for _ in range(64)]
    function = _ratio_loop if implementation == "loop" else _ratio_bincount

    def run_batch() -> float:
        total = 0.0
        for sizes in batch:
            total += function(sizes, 100)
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

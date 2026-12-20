from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import numpy as np
import pytest

if TYPE_CHECKING:
    import numpy.typing as npt
    from pytest_benchmark.fixture import BenchmarkFixture

_BATCH_TICKS: Final[int] = 64
_BULLET_COUNTS: Final[tuple[int, ...]] = (24, 25, 26)


def _make_raw_bullet_batches(
    count: int,
    seed: int = 0,
) -> list[list[object]]:
    rng = np.random.default_rng(seed)
    batches: list[list[object]] = []
    for _ in range(_BATCH_TICKS):
        xs = rng.uniform(0.0, 1000.0, size=count)
        ys = rng.uniform(0.0, 800.0, size=count)
        vxs = rng.uniform(-400.0, 400.0, size=count)
        vys = rng.uniform(-400.0, 400.0, size=count)
        tail_delta_xs = rng.uniform(-400.0, 400.0, size=count)
        tail_delta_ys = rng.uniform(-400.0, 400.0, size=count)
        headings = rng.uniform(0.0, 360.0, size=count)

        rows: list[object] = [  # type: ignore[bad-assignment]
            [
                xs.item(i),
                ys.item(i),
                vxs.item(i),
                vys.item(i),
                tail_delta_xs.item(i),
                tail_delta_ys.item(i),
                headings.item(i),
                1.0,
                12.0,
            ]
            for i in range(count)
        ]
        batches.append(rows)
    return batches


def _ingest_loop_batch(
    batches: list[list[object]],
    count: int,
    positions: npt.NDArray[np.float64],
    velocities: npt.NDArray[np.float64],
    headings: npt.NDArray[np.float64],
) -> float:
    for raw_bullets in batches:
        for i in range(count):
            row: list[float] = (  # type: ignore[bad-assignment]  # pyright: ignore[reportAssignmentType]
                raw_bullets[i]
            )
            positions[i, 0] = row[0]
            positions[i, 1] = row[1]
            velocities[i, 0] = row[2]
            velocities[i, 1] = row[3]
            headings[i] = row[6]
    return float(positions[0, 0])  # pyright: ignore[reportAny]


def _ingest_array_batch(
    batches: list[list[object]],
    count: int,
    positions: npt.NDArray[np.float64],
    velocities: npt.NDArray[np.float64],
    headings: npt.NDArray[np.float64],
) -> float:
    for raw_bullets in batches:
        raw_array = np.asarray(raw_bullets, dtype=np.float64)
        positions[:count, 0] = raw_array[:, 0]
        positions[:count, 1] = raw_array[:, 1]
        velocities[:count, 0] = raw_array[:, 2]
        velocities[:count, 1] = raw_array[:, 3]
        headings[:count] = raw_array[:, 6]
    return float(positions[0, 0])  # pyright: ignore[reportAny]


@pytest.mark.benchmark(disable_gc=True)
@pytest.mark.parametrize("count", _BULLET_COUNTS)
@pytest.mark.parametrize("implementation", ["loop", "as_array"])
def test_bullet_ingest_impl(
    benchmark: BenchmarkFixture,
    count: int,
    implementation: str,
) -> None:
    batches = _make_raw_bullet_batches(count=count, seed=0)
    positions = np.empty((count, 2), dtype=np.float64)
    velocities = np.empty((count, 2), dtype=np.float64)
    headings = np.empty(count, dtype=np.float64)

    def run_batch() -> float:
        if implementation == "loop":
            return _ingest_loop_batch(
                batches,
                count,
                positions,
                velocities,
                headings,
            )
        return _ingest_array_batch(
            batches,
            count,
            positions,
            velocities,
            headings,
        )

    result: float = (  # pyright: ignore[reportUnknownVariableType]
        benchmark.pedantic(  # pyright: ignore[reportUnknownMemberType]
            run_batch,
            warmup_rounds=30,
            rounds=800,
            iterations=25,
        )
    )
    assert math.isfinite(result)  # pyright: ignore[reportUnknownArgumentType]

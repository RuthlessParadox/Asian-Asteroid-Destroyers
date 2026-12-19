from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import numpy as np
import pytest

if TYPE_CHECKING:
    import numpy.typing as npt
    from pytest_benchmark.fixture import BenchmarkFixture

_BATCH_TICKS: Final[int] = 64
_ASTEROID_COUNTS: Final[tuple[int, ...]] = (16, 17, 18)


def _make_raw_asteroid_batches(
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
        sizes = rng.integers(1, 5, size=count)
        radii = sizes.astype(np.float64) * 8.0
        masses = 0.25 * np.pi * radii * radii

        rows: list[object] = [  # type: ignore[bad-assignment]
            [
                xs.item(i),
                ys.item(i),
                vxs.item(i),
                vys.item(i),
                sizes.item(i),
                masses.item(i),
                radii.item(i),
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
    sizes: npt.NDArray[np.int8],
    radii: npt.NDArray[np.float64],
) -> float:
    for raw_asteroids in batches:
        for i in range(count):
            row: list[float] = (  # type: ignore[bad-assignment]  # pyright: ignore[reportAssignmentType]
                raw_asteroids[i]
            )
            positions[i, 0] = row[0]
            positions[i, 1] = row[1]
            velocities[i, 0] = row[2]
            velocities[i, 1] = row[3]
            sizes[i] = row[4]
            radii[i] = row[6]
    return float(positions[0, 0])  # pyright: ignore[reportAny]


def _ingest_array_batch(
    batches: list[list[object]],
    count: int,
    positions: npt.NDArray[np.float64],
    velocities: npt.NDArray[np.float64],
    sizes: npt.NDArray[np.int8],
    radii: npt.NDArray[np.float64],
) -> float:
    for raw_asteroids in batches:
        raw_array = np.asarray(raw_asteroids, dtype=np.float64)
        positions[:count, 0] = raw_array[:, 0]
        positions[:count, 1] = raw_array[:, 1]
        velocities[:count, 0] = raw_array[:, 2]
        velocities[:count, 1] = raw_array[:, 3]
        sizes[:count] = raw_array[:, 4].astype(np.int8, copy=False)
        radii[:count] = raw_array[:, 6]
    return float(positions[0, 0])  # pyright: ignore[reportAny]


@pytest.mark.benchmark(disable_gc=True)
@pytest.mark.parametrize("count", _ASTEROID_COUNTS)
@pytest.mark.parametrize("implementation", ["loop", "as_array"])
def test_asteroid_ingest_impl(
    benchmark: BenchmarkFixture,
    count: int,
    implementation: str,
) -> None:
    batches = _make_raw_asteroid_batches(count=count, seed=0)
    positions = np.empty((count, 2), dtype=np.float64)
    velocities = np.empty((count, 2), dtype=np.float64)
    sizes = np.empty(count, dtype=np.int8)
    radii = np.empty(count, dtype=np.float64)

    def run_batch() -> float:
        if implementation == "loop":
            return _ingest_loop_batch(
                batches,
                count,
                positions,
                velocities,
                sizes,
                radii,
            )
        return _ingest_array_batch(
            batches,
            count,
            positions,
            velocities,
            sizes,
            radii,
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

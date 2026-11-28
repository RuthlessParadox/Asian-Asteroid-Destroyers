from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest

from asian_asteroid_destroyers.evokit import Timer, timer as timer_module

if TYPE_CHECKING:
    from collections.abc import Iterator


class _FakeClock:
    _iterator: Iterator[float]

    def __init__(self, values: list[float]) -> None:
        self._iterator = iter(values)

    def __call__(self) -> float:
        return next(self._iterator)


def test_start_and_stop_returns_elapsed_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock([100.0, 100.25])
    monkeypatch.setattr(
        timer_module.time,  # pyright: ignore[reportPrivateLocalImportUsage]
        "perf_counter",
        clock,
    )

    stopwatch = Timer()
    stopwatch.start()
    elapsed = stopwatch.stop()

    assert elapsed == pytest.approx(0.25)


def test_stop_resets_timer_so_second_stop_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock([10.0, 12.5])
    monkeypatch.setattr(
        timer_module.time,  # pyright: ignore[reportPrivateLocalImportUsage]
        "perf_counter",
        clock,
    )

    stopwatch = Timer()
    stopwatch.start()
    assert stopwatch.stop() == pytest.approx(2.5)

    with pytest.raises(ValueError, match="timer has not been started"):
        _ = stopwatch.stop()


def test_stop_without_start_raises_value_error() -> None:
    stopwatch = Timer()

    with pytest.raises(ValueError, match="timer has not been started"):
        _ = stopwatch.stop()


def test_can_reuse_timer_after_stopping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock([1.0, 1.5, 5.0, 6.25])
    monkeypatch.setattr(
        timer_module.time,  # pyright: ignore[reportPrivateLocalImportUsage]
        "perf_counter",
        clock,
    )

    stopwatch = Timer()

    stopwatch.start()
    assert stopwatch.stop() == pytest.approx(0.5)

    stopwatch.start()
    assert stopwatch.stop() == pytest.approx(1.25)


def test_restarting_before_stop_overwrites_start_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock([10.0, 20.0, 23.5])
    monkeypatch.setattr(
        timer_module.time,  # pyright: ignore[reportPrivateLocalImportUsage]
        "perf_counter",
        clock,
    )

    stopwatch = Timer()
    stopwatch.start()
    stopwatch.start()
    elapsed = stopwatch.stop()

    assert elapsed == pytest.approx(3.5)


def test_zero_elapsed_time(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock([42.0, 42.0])
    monkeypatch.setattr(
        timer_module.time,  # pyright: ignore[reportPrivateLocalImportUsage]
        "perf_counter",
        clock,
    )

    stopwatch = Timer()
    stopwatch.start()
    elapsed = stopwatch.stop()

    assert elapsed == 0.0


def test_negative_elapsed_time_when_clock_moves_backward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock([50.0, 47.5])
    monkeypatch.setattr(
        timer_module.time,  # pyright: ignore[reportPrivateLocalImportUsage]
        "perf_counter",
        clock,
    )

    stopwatch = Timer()
    stopwatch.start()
    elapsed = stopwatch.stop()

    assert elapsed == pytest.approx(-2.5)


def test_independent_timer_instances(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock([1.0, 2.0, 4.0, 7.0])
    monkeypatch.setattr(
        timer_module.time,  # pyright: ignore[reportPrivateLocalImportUsage]
        "perf_counter",
        clock,
    )

    first = Timer()
    second = Timer()

    first.start()
    second.start()
    assert first.stop() == pytest.approx(3.0)
    assert second.stop() == pytest.approx(5.0)


def test_clock_error_on_start_does_not_leave_timer_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_clock() -> float:
        raise RuntimeError("clock unavailable")

    monkeypatch.setattr(
        timer_module.time,  # pyright: ignore[reportPrivateLocalImportUsage]
        "perf_counter",
        failing_clock,
    )

    stopwatch = Timer()
    with pytest.raises(RuntimeError, match="clock unavailable"):
        stopwatch.start()

    with pytest.raises(ValueError, match="timer has not been started"):
        _ = stopwatch.stop()


def test_clock_error_on_stop_propagates_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def sometimes_failing_clock() -> float:
        nonlocal calls
        calls += 1
        if calls == 1:
            return 10.0
        raise OSError("clock read failed")

    monkeypatch.setattr(
        timer_module.time,  # pyright: ignore[reportPrivateLocalImportUsage]
        "perf_counter",
        sometimes_failing_clock,
    )

    stopwatch = Timer()
    stopwatch.start()

    with pytest.raises(OSError, match="clock read failed"):
        _ = stopwatch.stop()


def test_real_clock_smoke() -> None:
    stopwatch = Timer()
    stopwatch.start()
    time.sleep(0.01)
    elapsed = stopwatch.stop()

    assert elapsed >= 0.005

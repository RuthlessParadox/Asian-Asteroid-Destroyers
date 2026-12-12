import time

import pytest

from asian_asteroid_destroyers.evokit import Timer


class _FakeClock:
    __slots__: tuple[str, ...] = ("_now",)
    _now: float

    def __init__(self, initial: float = 0.0) -> None:
        self._now = initial

    def now(self) -> float:
        return self._now

    def advance(self, delta: float) -> None:
        self._now += delta


def test_real_clock_elapsed_is_non_negative_float() -> None:
    stopwatch = Timer()
    stopwatch.start()
    elapsed = stopwatch.stop()

    assert isinstance(elapsed, float)
    assert elapsed >= 0.0


def test_start_and_stop_returns_exact_elapsed_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock(initial=100.0)
    monkeypatch.setattr(time, "perf_counter", clock.now)

    stopwatch = Timer()
    stopwatch.start()
    clock.advance(2.5)
    elapsed = stopwatch.stop()

    assert isinstance(elapsed, float)
    assert elapsed == pytest.approx(2.5)


def test_zero_elapsed_time_when_clock_does_not_advance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock(initial=42.0)
    monkeypatch.setattr(time, "perf_counter", clock.now)

    stopwatch = Timer()
    stopwatch.start()
    elapsed = stopwatch.stop()

    assert isinstance(elapsed, float)
    assert elapsed == 0.0


def test_stop_before_start_raises_value_error() -> None:
    stopwatch = Timer()

    with pytest.raises(ValueError, match="timer has not been started"):
        _ = stopwatch.stop()


def test_stop_resets_timer_so_second_stop_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock(initial=10.0)
    monkeypatch.setattr(time, "perf_counter", clock.now)

    stopwatch = Timer()
    stopwatch.start()
    clock.advance(1.25)
    assert stopwatch.stop() == pytest.approx(1.25)

    with pytest.raises(ValueError, match="timer has not been started"):
        _ = stopwatch.stop()


def test_can_reuse_timer_after_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock(initial=5.0)
    monkeypatch.setattr(time, "perf_counter", clock.now)

    stopwatch = Timer()

    stopwatch.start()
    clock.advance(1.0)
    assert stopwatch.stop() == pytest.approx(1.0)

    clock.advance(50.0)
    stopwatch.start()
    clock.advance(3.75)
    assert stopwatch.stop() == pytest.approx(3.75)


def test_starting_while_running_resets_start_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock(initial=10.0)
    monkeypatch.setattr(time, "perf_counter", clock.now)

    stopwatch = Timer()
    stopwatch.start()
    clock.advance(4.0)
    stopwatch.start()
    clock.advance(1.5)
    elapsed = stopwatch.stop()

    assert elapsed == pytest.approx(1.5)


def test_multiple_timers_are_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock(initial=0.0)
    monkeypatch.setattr(time, "perf_counter", clock.now)

    first = Timer()
    second = Timer()

    first.start()
    clock.advance(2.0)
    second.start()
    clock.advance(3.0)

    assert second.stop() == pytest.approx(3.0)

    clock.advance(1.0)
    assert first.stop() == pytest.approx(6.0)

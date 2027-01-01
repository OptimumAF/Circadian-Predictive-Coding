"""Measure one serving reader alongside a time-bounded refusal loop."""

from collections.abc import Callable
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any

JOIN_SECONDS = 2.0


def pressure(
    serve: Callable[[], None],
    refuse: Callable[[int], None],
    checkpoint: Callable[[int], None],
    report: dict[str, Any],
    *,
    intervals: int = 12,
    seconds: float = 5.0,
    max_calls: int = 2_000_000,
) -> None:
    """Measure completed calls in each window. Reads continue during checkpoints."""
    if type(intervals) is not int or not 1 <= intervals <= 60:
        raise ValueError("expected 1..60 intervals")
    if type(seconds) not in (float, int) or not 0 < seconds <= 60:
        raise ValueError("expected a positive interval of at most 60 seconds")
    if type(max_calls) is not int or max_calls < 1:
        raise ValueError("expected a positive call limit")

    samples: list[dict[str, int | float]] = []
    evidence: dict[str, Any] = dict(
        intervals_requested=intervals,
        seconds_per_interval=seconds,
        max_calls_per_side=max_calls,
        intervals=samples,
        reader_stopped=False,
    )
    report["pressure"] = evidence
    stop = Event()
    lock = Lock()
    failure: BaseException | None = None
    reads = refusals = 0

    def fail(exc: BaseException) -> None:
        nonlocal failure
        with lock:
            if failure is None:
                failure = exc
            stop.set()

    def reader() -> None:
        nonlocal reads
        try:
            while not stop.is_set():
                if reads >= max_calls:
                    raise RuntimeError("read limit reached")
                serve()
                with lock:
                    reads += 1
        except BaseException as exc:
            fail(exc)

    worker = Thread(target=reader, name="consolidation-reader", daemon=True)
    started = monotonic()
    worker.start()
    try:
        for _ in range(intervals):
            with lock:
                before = reads
                begin = monotonic()
            previous = refusals
            while not stop.is_set() and monotonic() - begin < seconds:
                if refusals >= max_calls:
                    raise RuntimeError("refusal limit reached")
                refuse(refusals)
                refusals += 1
            with lock:
                elapsed = monotonic() - begin
                completed = reads - before
            samples.append(
                dict(reads=completed, refusals=refusals - previous, elapsed_seconds=elapsed)
            )
            if stop.is_set():
                break
            if not completed or refusals == previous:
                raise RuntimeError("both sides must progress in every interval")
            checkpoint(refusals)
            if stop.is_set():
                break
    except BaseException as exc:
        fail(exc)
    finally:
        stop.set()
        worker.join(timeout=JOIN_SECONDS)
        stopped = not worker.is_alive()
        with lock:
            evidence.update(
                reads=reads,
                refusals=refusals,
                elapsed_seconds=monotonic() - started,
                reader_stopped=stopped,
            )
    if failure is not None:
        raise failure
    if not stopped:
        raise TimeoutError("serving reader failed to stop")

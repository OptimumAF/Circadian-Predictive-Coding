"""Prospective storage for four-row repeated TRAIN feedback, with no study entry point."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from scripts.long_feedback_schedule import SCHEDULE
from src.core.learner_ports import TrainingDiagnostic

Matrix = NDArray[np.float64]
Train = Callable[[Matrix, Matrix], TrainingDiagnostic]
BLOCK_ROWS = 4
PAIR_BYTES = BLOCK_ROWS * 3 * 8
FULL_ROWS = BLOCK_ROWS * SCHEDULE.repeats
FULL_BYTES = PAIR_BYTES * SCHEDULE.repeats


def _capture(rows: Matrix, columns: int) -> bytes:
    if (
        type(rows) is not np.ndarray
        or rows.shape != (BLOCK_ROWS, columns)
        or rows.dtype != np.float64
        or rows.dtype.metadata is not None
    ):
        raise ValueError("expected four native float64 rows with the declared width")
    # Preserve the sign of zero and logical row order even for strided input.
    return rows.tobytes(order="C")


def _view(payload: bytes, columns: int) -> Matrix:
    if type(payload) is not bytes or len(payload) != BLOCK_ROWS * columns * 8:
        raise ValueError("invalid literal TRAIN block")
    rows = np.frombuffer(payload, dtype=np.float64).reshape(BLOCK_ROWS, columns)
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite TRAIN block")
    if columns == 1 and not ((rows == 0.0) | (rows == 1.0)).all():
        raise ValueError("expected binary arrived labels")
    return rows


@dataclass(frozen=True, slots=True, init=False, repr=False)
class ObservedRows:
    """The feature payload alone, before the corresponding label is available."""

    data: bytes

    def __init__(self, features: Matrix) -> None:
        data = _capture(features, 2)
        _view(data, 2)
        object.__setattr__(self, "data", data)


@dataclass(frozen=True, slots=True, init=False, repr=False)
class ArrivedRows:
    """Only the targets supplied by the trusted label arrival."""

    data: bytes

    def __init__(self, targets: Matrix) -> None:
        data = _capture(targets, 1)
        _view(data, 1)
        object.__setattr__(self, "data", data)


def _expand(block: Matrix, repeats: int) -> Matrix:
    """Fill one owned C array in block-major order, without an intermediate tile."""
    rows, columns = block.shape
    result = np.empty((repeats * rows, columns), dtype=np.float64)
    result.reshape(repeats, rows, columns)[:] = block
    return result


@dataclass(frozen=True, slots=True)
class RestorationWork:
    charged: int = 0
    charged_rows: int = 0
    charged_bytes: int = 0
    attempted: int = 0
    returned: int = 0


class RestorationMeter:
    """One serial writer's fixed allowance. Never own an inbox, batch or learner."""

    def __init__(self, max_packets: int) -> None:
        if type(max_packets) is not int or not 1 <= max_packets <= len(SCHEDULE.packets):
            raise ValueError("expected a positive packet allowance within one arm")
        self._limit = max_packets
        self._gate = Lock()
        self._failed = False
        self._work = RestorationWork()

    @property
    def work(self) -> RestorationWork:
        return replace(self._work)

    def train_batch(
        self, observed: ObservedRows, arrived: ArrivedRows, train: Train
    ) -> TrainingDiagnostic:
        """Call once inside the existing paid TRAIN path, outside its native-only timer."""
        return self._submit(observed, arrived, train, repeats=SCHEDULE.repeats)

    def _submit(
        self, observed: ObservedRows, arrived: ArrivedRows, train: Train, *, repeats: int
    ) -> TrainingDiagnostic:
        """Keep the copy kernel and charging together even for tiny literal controls."""
        if not self._gate.acquire(blocking=False):
            raise RuntimeError("TRAIN restoration already active")
        try:
            work = self._work
            if self._failed or work.charged >= self._limit:
                raise RuntimeError("TRAIN restoration stopped or exhausted")
            if type(observed) is not ObservedRows or type(arrived) is not ArrivedRows:
                raise ValueError("expected distinct observation and arrival blocks")
            if (
                type(repeats) is not int
                or not 1 <= repeats <= SCHEDULE.repeats
                or not callable(train)
            ):
                raise ValueError("invalid restoration geometry or training port")
            # A failed allocation or an uncertain native call cannot renew this arm.
            self._work = replace(
                work,
                charged=work.charged + 1,
                charged_rows=work.charged_rows + BLOCK_ROWS * repeats,
                charged_bytes=work.charged_bytes + PAIR_BYTES * repeats,
            )
            try:
                features = _view(observed.data, 2)
                targets = _view(arrived.data, 1)
                x = _expand(features, repeats)
                y = _expand(targets, repeats)
                self._work = replace(self._work, attempted=work.attempted + 1)
                diagnostic = train(x, y)
                self._work = replace(self._work, returned=work.returned + 1)
                if type(diagnostic) is not TrainingDiagnostic:
                    raise ValueError("training port returned an invalid diagnostic")
                return diagnostic
            except BaseException:
                self._failed = True
                raise
        finally:
            self._gate.release()

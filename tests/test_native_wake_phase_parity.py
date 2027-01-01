"""One fixed synthetic wake per path. The observer reads only scripted integers."""

from collections import deque
from dataclasses import fields, is_dataclass
from math import isfinite
from typing import Any

import numpy as np

from src.core.circadian_predictive_coding import CircadianConfig, CircadianPredictiveCodingNetwork
from src.core.wake_phase_timing import WakePhaseTiming


def _network() -> CircadianPredictiveCodingNetwork:
    return CircadianPredictiveCodingNetwork(
        input_dim=2,
        hidden_dim=3,
        min_hidden_dim=3,
        max_hidden_dim=3,
        seed=17,
        circadian_config=CircadianConfig(sleep_mode="disabled", replay_memory_size=1),
    )


def _same(left: Any, right: Any) -> None:
    # Compare the entire live dictionary so a stray observer field cannot disappear
    # behind a selected parameter list or a checkpoint filter.
    assert type(left) is type(right)
    if isinstance(left, np.ndarray):
        assert left.dtype == right.dtype and left.shape == right.shape
        assert left.tobytes() == right.tobytes()
    elif isinstance(left, np.random.Generator):
        _same(left.bit_generator.state, right.bit_generator.state)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _same(left[key], right[key])
    elif isinstance(left, (deque, list, tuple)):
        if isinstance(left, deque):
            assert left.maxlen == right.maxlen
        for a, b in zip(left, right, strict=True):
            _same(a, b)
    elif is_dataclass(left):
        for field in fields(left):
            _same(getattr(left, field.name), getattr(right, field.name))
    elif isinstance(left, float):
        assert isfinite(left) and left.hex() == right.hex()
    else:
        assert left == right


def test_observed_wake_matches_default_diagnostic_and_full_state() -> None:
    x = np.array([[0.25, 0.75], [0.75, 0.25]], dtype=np.float64)
    y = np.array([[0.0], [1.0]], dtype=np.float64)
    reads = 0

    def tick() -> int:
        nonlocal reads
        reads += 1
        return (10, 12, 17, 24)[reads - 1]

    plain = _network()
    expected = plain.train_epoch(x.copy(), y.copy(), 0.01, 2, 0.1)
    timed = _network()
    timer = WakePhaseTiming(clock=tick)
    observed = timed.train_epoch(x.copy(), y.copy(), 0.01, 2, 0.1, phase_timing=timer)

    assert isfinite(expected.energy)
    _same(expected, observed)
    _same(vars(plain), vars(timed))
    clocks = timed.get_sleep_clocks()
    assert (clocks.wake_batches, clocks.wake_examples, clocks.wake_batches_since_sleep) == (1, 2, 1)
    assert (clocks.replay_updates, clocks.sleep_events) == (0, 0)
    assert len(timed._replay_memory) == timed._replay_memory.maxlen == 1
    saved = timed._replay_memory[0]
    _same(saved.input_batch, x)
    _same(saved.target_batch, y)
    assert reads == 4
    assert timer.snapshot() == [
        {"stage": "relaxation", "elapsed_ns": 2, "raised": False},
        {"stage": "update", "elapsed_ns": 5, "raised": False},
        {"stage": "bookkeeping", "elapsed_ns": 7, "raised": False},
    ]

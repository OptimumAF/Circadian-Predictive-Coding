"""Prospective literal arithmetic and bounded software controls. No live packet or learner."""

from struct import pack
from typing import Any

import numpy as np
import pytest

from scripts import feedback_train_blocks as blocks
from src.core.learner_ports import TrainingDiagnostic


def features() -> blocks.ObservedRows:
    return blocks.ObservedRows(
        np.array([[-0.0, 0.5], [1.0, -2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
    )


def targets() -> blocks.ArrivedRows:
    return blocks.ArrivedRows(np.array([[1.0], [-0.0], [0.0], [1.0]], dtype=np.float64))


def limit_copies(monkeypatch: pytest.MonkeyPatch, remaining: int) -> None:
    """Stop excess physical work before the real allocation even on geometry drift."""
    expand = blocks._expand

    def bounded(block, repeats):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or repeats != 2 or block.shape not in ((4, 2), (4, 1)):
            raise AssertionError("unexpected expansion")
        return expand(block, repeats)

    monkeypatch.setattr(blocks, "_expand", bounded)


class Tiny:
    """Debit the scripted entry even for a denial. No physical payload exceeds eight rows."""

    def __init__(self, *, entries: int, paid: int, sinks: int) -> None:
        self.meter = blocks.RestorationMeter(paid)
        self.entries = entries
        self.sinks = sinks
        self.observation = features()
        self.arrival = targets()
        self.fail = False
        self.nested = False

    def enter(self, *, reverse: bool = False) -> TrainingDiagnostic:
        self.entries -= 1
        if self.entries < 0:
            raise AssertionError("unexpected scope entry")
        pair: tuple[Any, Any] = (self.observation, self.arrival)
        if reverse:
            pair = self.arrival, self.observation
        return self.meter._submit(*pair, self.receive, repeats=2)

    def receive(self, x: blocks.Matrix, y: blocks.Matrix) -> TrainingDiagnostic:
        self.sinks -= 1
        if self.sinks < 0:
            raise AssertionError("unexpected sink call")
        assert x.shape == (8, 2) and y.shape == (8, 1)
        assert x.dtype == y.dtype == np.float64
        assert x.flags.owndata and x.flags.c_contiguous and x.flags.writeable
        assert y.flags.owndata and y.flags.c_contiguous and y.flags.writeable
        assert x.tobytes() == self.observation.data * 2
        assert y.tobytes() == self.arrival.data * 2
        assert not np.shares_memory(x, y)
        x.fill(9.0)
        y.fill(9.0)
        if self.fail:
            raise RuntimeError("injected TRAIN fault")
        if self.nested:
            self.nested = False
            with pytest.raises(RuntimeError, match="active"):
                self.enter()
        return TrainingDiagnostic("inert", 1.0)

    def verify(self, work: blocks.RestorationWork) -> None:
        assert self.entries == self.sinks == 0
        assert self.meter.work == work


def test_only_arithmetic_for_the_full_arm():
    assert blocks.FULL_ROWS == 4096
    assert blocks.FULL_BYTES == 98_304
    assert blocks.PAIR_BYTES == 96
    assert blocks.FULL_BYTES * 512 == 48 * 1024**2
    assert blocks.PAIR_BYTES * 512 == 48 * 1024


def test_observation_owns_the_strided_rows_before_any_label():
    source = np.array([[0.5, -0.0], [1.0, -2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
    observed = blocks.ObservedRows(source[:, ::-1])
    source.fill(8.0)
    assert type(observed.data) is bytes and len(observed.data) == 64
    assert observed.data == pack("=8d", -0.0, 0.5, -2.0, 1.0, 4.0, 3.0, 6.0, 5.0)
    assert not hasattr(observed, "targets")


def test_arrived_targets_own_their_signed_zero():
    source = np.array([[1.0], [-0.0], [0.0], [1.0]], dtype=np.float64)
    arrived = blocks.ArrivedRows(source)
    source.fill(1.0)
    assert type(arrived.data) is bytes and len(arrived.data) == 32
    assert arrived.data == pack("=4d", 1.0, -0.0, 0.0, 1.0)


def test_observation_cannot_store_a_label_column():
    with pytest.raises(ValueError):
        blocks.ObservedRows(np.zeros((4, 1), dtype=np.float64))


def test_label_must_be_binary():
    with pytest.raises(ValueError):
        blocks.ArrivedRows(np.array([[1.0], [0.0], [0.5], [1.0]], dtype=np.float64))


def test_no_observation_dtype_conversion():
    with pytest.raises(ValueError):
        blocks.ObservedRows(np.zeros((4, 2), dtype=np.float32))


def test_no_nonfinite_observation():
    with pytest.raises(ValueError):
        blocks.ObservedRows(np.full((4, 2), np.inf, dtype=np.float64))


def test_block_major_restore_and_no_credit_after_success(monkeypatch):
    limit_copies(monkeypatch, 2)
    tiny = Tiny(entries=2, paid=1, sinks=1)
    assert tiny.enter() == TrainingDiagnostic("inert", 1.0)
    with pytest.raises(RuntimeError, match="exhausted"):
        tiny.enter()
    tiny.verify(blocks.RestorationWork(1, 8, 192, 1, 1))


def test_failed_sink_keeps_the_charge_and_stops(monkeypatch):
    limit_copies(monkeypatch, 2)
    tiny = Tiny(entries=2, paid=2, sinks=1)
    tiny.fail = True
    with pytest.raises(RuntimeError, match="injected TRAIN fault"):
        tiny.enter()
    with pytest.raises(RuntimeError, match="stopped"):
        tiny.enter()
    tiny.verify(blocks.RestorationWork(1, 8, 192, 1, 0))


def test_charge_precedes_the_first_expansion(monkeypatch):
    tiny = Tiny(entries=1, paid=1, sinks=0)
    spent = blocks.RestorationWork(1, 8, 192, 0, 0)
    attempts = 0

    def refuse(block, repeats):
        nonlocal attempts
        attempts += 1
        assert attempts == 1 and repeats == 2 and block.shape == (4, 2)
        assert tiny.meter.work == spent
        raise MemoryError("injected allocation refusal")

    monkeypatch.setattr(blocks, "_expand", refuse)
    with pytest.raises(MemoryError, match="injected allocation refusal"):
        tiny.enter()
    assert attempts == 1
    tiny.verify(spent)


def test_reversed_blocks_refuse_before_storage_work(monkeypatch):
    limit_copies(monkeypatch, 0)
    tiny = Tiny(entries=1, paid=1, sinks=0)
    with pytest.raises(ValueError, match="distinct"):
        tiny.enter(reverse=True)
    tiny.verify(blocks.RestorationWork())


def test_changed_output_cannot_reach_a_later_restore_or_renew_an_active_call(monkeypatch):
    limit_copies(monkeypatch, 4)
    tiny = Tiny(entries=3, paid=2, sinks=2)
    tiny.nested = True
    tiny.enter()
    tiny.enter()
    tiny.verify(blocks.RestorationWork(2, 16, 384, 2, 2))

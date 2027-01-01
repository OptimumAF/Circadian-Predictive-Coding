"""Literal storage tags and scripted boundaries for the optional role observer."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.app.matched_feature_timing import FeatureTiming
from src.app.matched_head_benchmark import _materialize_role_features


class _Payload:
    shape = (1, 1)

    def to(self, device):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def contiguous(self):
        return self

    def numel(self):
        return 1

    def element_size(self):
        return 4


class _Unreadable(_Payload):
    @property
    def dtype(self):
        raise RuntimeError("storage tag unavailable")


class _Tagged(_Payload):
    def __init__(self, name):
        self.dtype = name


def _observe(last_target):
    ticks = Mock(side_effect=range(22))
    barriers = Mock()
    runtime = SimpleNamespace(no_grad=nullcontext, cuda=SimpleNamespace(synchronize=barriers))
    timer = FeatureTiming(ticks)
    pairs = [(_Tagged("float32"), _Tagged("int32")), (_Tagged("int32"), last_target)]
    outputs = iter((_Tagged("int32"), _Tagged("float32")))

    def collect():
        return timer.materialize(runtime, lambda _: next(outputs), pairs, "cuda")

    return timer, collect, ticks, barriers


def test_equal_bytes_preserve_ordered_storage_tags_and_snapshot_ownership():
    timer, collect, ticks, barriers = _observe(_Payload())
    collect()
    report = timer.snapshot()
    assert report["input_bytes"] == report["feature_bytes"] == report["label_bytes"] == 8
    expected = [
        {"input": "float32", "feature": "int32", "target": "int32"},
        {"input": "int32", "feature": "float32", "target": None},
    ]
    assert report["batch_dtypes"] == expected
    report["batch_dtypes"][0]["input"] = "changed"
    report["batch_dtypes"].pop()
    assert timer.snapshot()["batch_dtypes"] == expected
    assert ticks.call_count == 22
    assert barriers.call_count == 14


def test_failed_last_storage_tag_keeps_only_complete_batches():
    timer, collect, ticks, barriers = _observe(_Unreadable())
    with pytest.raises(RuntimeError, match="storage tag unavailable"):
        collect()
    report = timer.snapshot()
    assert report["batch_dtypes"] == [{"input": "float32", "feature": "int32", "target": "int32"}]
    assert report["batches"] == report["examples"] == 1
    assert report["input_bytes"] == report["feature_bytes"] == report["label_bytes"] == 4
    assert report["stages"]["return_cpu"]["returns"] == 2
    assert report["stages"]["role"]["raised"] == 1
    assert ticks.call_count == 20
    assert barriers.call_count == 14


def test_ordinary_role_never_reads_storage_tags():
    runtime = SimpleNamespace(
        no_grad=nullcontext,
        random=SimpleNamespace(
            fork_rng=lambda *, devices: nullcontext(),
            default_generator=SimpleNamespace(manual_seed=lambda _: None),
        ),
    )
    pair = (_Unreadable(), _Unreadable())
    assert _materialize_role_features(runtime, lambda x: x, [pair], "cpu", 1) == (pair,)

"""Scripted, uneven feature batches. No dataset, accelerator or model execution."""

from contextlib import contextmanager, nullcontext
from itertools import count
from random import Random
from types import SimpleNamespace

import pytest

from src.app import matched_feature_timing as timing
from src.app import matched_head_benchmark as matched


class Tensor:
    def __init__(self, rows, width, size):
        self.shape = (rows, width)
        self.size = size

    def to(self, device):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def contiguous(self):
        return self

    def numel(self):
        return self.shape[0] * self.shape[1]

    def element_size(self):
        return self.size


def batches():
    return [(Tensor(n, 3, 4), Tensor(n, 1, 8)) for n in (4, 1)]


def forward(images):
    return Tensor(images.shape[0], 2, 4)


def runtime(sync=None):
    rng = Random(97)

    @contextmanager
    def fork_rng(*, devices):
        assert devices == []
        state = rng.getstate()
        try:
            yield
        finally:
            rng.setstate(state)

    return SimpleNamespace(
        no_grad=nullcontext,
        cuda=SimpleNamespace(synchronize=sync),
        random=SimpleNamespace(
            fork_rng=fork_rng, default_generator=SimpleNamespace(manual_seed=rng.seed)
        ),
        rng=rng,
    )


def test_uneven_batches_include_iterator_and_exhaustion_and_sync_each_device_boundary():
    events = []

    def sync(*, device):
        assert device == "cuda:2"
        events.append("sync")

    def clock():
        events.append("tick")
        return 5 * events.count("tick")

    class Loader:
        def __iter__(self):
            events.append("iterator")
            return iter(batches())

    def predict(inputs):
        events.append("forward")
        return forward(inputs)

    timer = timing.FeatureTiming(clock)
    bank = matched._materialize_role_features(
        runtime(sync), predict, Loader(), "cuda:2", 101, timing=timer
    )
    report = timer.snapshot()
    assert [targets.shape[0] for _, targets in bank] == [4, 1]
    assert report["batches"] == 2 and report["examples"] == 5
    assert (report["input_bytes"], report["feature_bytes"], report["label_bytes"]) == (60, 40, 40)
    stages = report["stages"]
    assert {k: (s["attempts"], s["returns"], s["inclusive_ns"]) for k, s in stages.items()} == {
        "role": (1, 1, 105),
        "iterator": (1, 1, 5),
        "load": (3, 2, 15),
        "transfer": (2, 2, 10),
        "forward": (2, 2, 10),
        "return_cpu": (2, 2, 10),
    }
    assert stages["load"]["exhausted"] == 1
    assert all(s["raised"] == s["timing_errors"] == 0 for s in stages.values())
    edge = ["sync", "tick"]
    expected = edge + ["tick", "iterator", "tick"]
    for _ in bank:
        expected += ["tick", "tick"] + edge * 3 + ["forward"] + edge * 3
    assert events == expected + ["tick", "tick"] + edge
    stages["role"]["attempts"] = 90
    assert timer.snapshot()["stages"]["role"]["attempts"] == 1


def test_ordinary_path_stays_unobserved_and_seeded_values_match(monkeypatch):
    torch = runtime()
    initial = torch.rng.getstate()
    visits = []

    def predict(images):
        visits.append(torch.rng.random())
        return images

    def forbidden(*args):
        raise AssertionError("unexpected observation")

    loader = batches()
    with monkeypatch.context() as ordinary:
        ordinary.setattr(matched, "sync_device", forbidden)
        ordinary.setattr(timing, "sync_device", forbidden)
        ordinary.setattr(timing.FeatureTiming, "_boundary", forbidden)
        expected = matched._materialize_role_features(torch, predict, loader, "cpu", 102)
    assert torch.rng.getstate() == initial
    observed = matched._materialize_role_features(
        torch, predict, loader, "cpu", 102, timing=timing.FeatureTiming(count().__next__)
    )
    assert expected == observed == tuple(loader)
    assert visits[:2] == visits[2:]
    assert visits[0] == Random(102).random()
    assert torch.rng.getstate() == initial


def test_exhausted_empty_role_retains_the_original_refusal_and_is_single_use():
    timer = timing.FeatureTiming(count().__next__)
    with pytest.raises(ValueError, match="no batches"):
        timer.materialize(runtime(), forward, [], "cpu")
    stages = timer.snapshot()["stages"]
    assert stages["load"]["exhausted"] == 1
    assert stages["load"]["returns"] == stages["load"]["raised"] == 0
    assert stages["role"]["raised"] == 1
    with pytest.raises(ValueError, match="one data role"):
        timer.materialize(runtime(), forward, batches(), "cpu")


@pytest.mark.parametrize("stage", ["iterator", "load", "transfer", "forward", "return_cpu"])
def test_failure_charges_attempt_and_preserves_completed_prefix_and_rng(stage, monkeypatch):
    torch = runtime()
    initial = torch.rng.getstate()
    first, second = batches()
    timer = timing.FeatureTiming(count().__next__)

    def fail(*args):
        torch.rng.random()
        raise RuntimeError("fixture fault")

    class Loader:
        def __iter__(self):
            if stage == "iterator":
                fail()
            return self.generate()

        def generate(self):
            yield first
            if stage == "load":
                fail()
            yield second

    def predict(images):
        if stage == "forward" and images is second[0]:
            fail()
        return forward(images)

    if stage == "transfer":
        monkeypatch.setattr(second[0], "to", fail)
    if stage == "return_cpu":
        monkeypatch.setattr(second[1], "cpu", fail)
    with pytest.raises(RuntimeError, match="fixture fault"):
        matched._materialize_role_features(torch, predict, Loader(), "cpu", 103, timing=timer)
    assert torch.rng.getstate() == initial
    report = timer.snapshot()
    done = int(stage != "iterator")
    assert report["batches"] == done and report["examples"] == done * 4
    assert report["input_bytes"] == done * 48
    assert report["feature_bytes"] == report["label_bytes"] == done * 32
    assert report["stages"]["role"]["raised"] == 1
    assert report["stages"][stage]["raised"] == 1
    assert report["stages"][stage]["inclusive_ns"] == done + 1


def test_secondary_sync_failures_do_not_replace_the_primary_forward_failure():
    failed = False

    def predict(images):
        nonlocal failed
        failed = True
        raise RuntimeError("primary")

    def sync(*, device):
        if failed:
            raise ValueError("secondary")

    timer = timing.FeatureTiming(count().__next__)
    with pytest.raises(RuntimeError, match="primary"):
        timer.materialize(runtime(sync), predict, batches(), "cuda")
    for name in ("forward", "role"):
        stage = timer.snapshot()["stages"][name]
        assert stage["raised"] == stage["timing_errors"] == 1
        assert stage["inclusive_ns"] == 0


@pytest.mark.parametrize("ticks", [[-1], [True], [0.1], [4, 3, 5], [1, 2, 3, 4, 5, 6, 7, 6, 9]])
def test_bad_clock_fails_closed_and_prevents_reuse(ticks):
    timer = timing.FeatureTiming(iter(ticks).__next__)
    with pytest.raises(ValueError, match="clock"):
        timer.materialize(runtime(), forward, batches(), "cpu")
    assert sum(s["timing_errors"] for s in timer.snapshot()["stages"].values()) == 1
    with pytest.raises(ValueError, match="one data role"):
        timer.materialize(runtime(), forward, batches(), "cpu")


def test_failed_role_end_keeps_completed_work_but_refuses_the_result():
    ticks = iter([*range(21), 18])
    timer = timing.FeatureTiming(ticks.__next__)
    with pytest.raises(ValueError, match="clock"):
        timer.materialize(runtime(), forward, batches(), "cpu")
    report = timer.snapshot()
    role = report["stages"]["role"]
    assert role["attempts"] == role["returns"] == role["timing_errors"] == 1
    assert role["raised"] == role["inclusive_ns"] == 0
    assert report["batches"] == 2 and report["examples"] == 5


def test_failed_byte_observation_keeps_whole_batch_counts(monkeypatch):
    first, second = batches()

    def fail():
        raise RuntimeError("missing metadata")

    monkeypatch.setattr(second[1], "element_size", fail)
    timer = timing.FeatureTiming(count().__next__)
    with pytest.raises(RuntimeError, match="missing metadata"):
        timer.materialize(runtime(), forward, [first, second], "cpu")
    report = timer.snapshot()
    assert report["batches"] == 1 and report["examples"] == 4
    assert report["input_bytes"] == 48
    assert report["feature_bytes"] == report["label_bytes"] == 32
    assert report["stages"]["return_cpu"]["returns"] == 2
    assert report["stages"]["role"]["raised"] == 1


def test_cpu_rng_and_outputs_match_with_and_without_observation(torch):
    before = torch.random.get_rng_state()
    batches = [(torch.ones(n, 2), torch.arange(n)) for n in (3, 1)]
    device = torch.device("cpu")

    def sample(images):
        return images + torch.rand_like(images)

    ordinary = matched._materialize_role_features(torch, sample, batches, device, 17)
    assert torch.equal(before, torch.random.get_rng_state())
    timer = timing.FeatureTiming(count().__next__)
    observed = matched._materialize_role_features(torch, sample, batches, device, 17, timing=timer)
    assert torch.equal(before, torch.random.get_rng_state())
    for (x, y), (other_x, other_y) in zip(ordinary, observed, strict=True):
        assert torch.equal(x, other_x) and torch.equal(y, other_y)
    assert timer.snapshot()["examples"] == 4

    def fail(images):
        sample(images)
        raise RuntimeError("scripted failure after CPU draw")

    failed = timing.FeatureTiming(count().__next__)
    with pytest.raises(RuntimeError, match="after CPU draw"):
        matched._materialize_role_features(torch, fail, batches, device, 17, timing=failed)
    assert torch.equal(before, torch.random.get_rng_state())
    assert failed.snapshot()["stages"]["forward"]["raised"] == 1

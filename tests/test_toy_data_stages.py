"""Scripted data and clocks only. Stop at the training boundary."""

from types import SimpleNamespace
from typing import Any

import pytest

from src.app import experiment_runner as runner
from src.app.toy_component_profile import ToyComponentProfile


def _exercise(
    monkeypatch: pytest.MonkeyPatch,
    ticks: list[int | Exception],
    *,
    stop: str = "train",
    enabled: bool = True,
) -> ToyComponentProfile:
    data, train, validation = object(), object(), object()
    events: list[str] = []
    failure = RuntimeError(stop)
    scripted = iter(ticks)

    def clock() -> int:
        events.append("tick")
        tick = next(scripted)
        if isinstance(tick, Exception):
            raise tick
        return tick

    profile = ToyComponentProfile(clock)

    def generate(*, sample_count: int, noise_scale: float, seed: int) -> object:
        events.append("generate")
        assert (sample_count, noise_scale, seed) == (42, 0.75, 9)
        if stop == "generate":
            raise failure
        return data

    def split(dataset: object, *, validation_fraction: float, seed: int) -> SimpleNamespace:
        events.append("split")
        assert dataset is data
        assert (validation_fraction, seed) == (0.25, 26)
        if stop == "split":
            raise failure
        return SimpleNamespace(train=train, validation=validation, split_hashes={})

    def training_boundary(**kwargs: Any) -> None:
        events.append("train")
        assert kwargs["train_data"] is train and kwargs["validation_data"] is validation
        assert kwargs.get("component_profile") is (profile if enabled else None)
        raise failure

    monkeypatch.setattr(runner, "generate_two_cluster_dataset", generate)
    monkeypatch.setattr(runner, "split_training_validation", split)
    monkeypatch.setattr(runner, "_train_toy_models", training_boundary)
    config = runner.ExperimentConfig(
        sample_count=42, noise_scale=0.75, random_seed=9, validation_fraction=0.25
    )
    with pytest.raises(RuntimeError) as error:
        runner.run_experiment(config, component_profile=profile if enabled else None)
    assert error.value is failure
    stages = ["generate"] if stop == "generate" else ["generate", "split"]
    expected = ["tick"] if enabled else []
    for stage in stages:
        expected.extend(["tick", stage, "tick"] if enabled else [stage])
    if stop == "train":
        expected.append("train")
    if enabled:
        expected.append("tick")
    assert events == expected
    return profile


def test_data_stages_are_nested_and_independent_of_wake_and_sleep(monkeypatch):
    profile = _exercise(monkeypatch, [10, 15, 30, 35, 39, 60])
    report = profile.snapshot()
    assert report["experiment"]["elapsed_ns"] == 50
    assert report["data_stages"] == [
        {"stage": "generate", "raised": False, "elapsed_ns": 15},
        {"stage": "split", "raised": False, "elapsed_ns": 4},
    ]
    assert report["calls"] == [] and report["call_counts"] == {}
    assert report["missing_call_intervals"] == 0
    report["data_stages"][0]["elapsed_ns"] = -1
    assert profile.snapshot()["data_stages"][0]["elapsed_ns"] == 15


@pytest.mark.parametrize("bad", [OSError("clock"), 9, True])
def test_unavailable_generation_tick_keeps_the_valid_zero_length_split(monkeypatch, bad):
    report = _exercise(monkeypatch, [10, 12, bad, 14, 14, 20]).snapshot()
    assert report["data_stages"][0]["elapsed_ns"] is None
    assert report["data_stages"][1]["elapsed_ns"] == 0
    assert report["missing_call_intervals"] == 0


def test_generator_error_leaves_only_the_attempted_stage(monkeypatch):
    report = _exercise(monkeypatch, [1, 2, 8, 9], stop="generate").snapshot()
    assert report["experiment"]["raised"] is True
    assert report["data_stages"] == [{"stage": "generate", "raised": True, "elapsed_ns": 6}]


def test_split_error_survives_an_unavailable_end_tick(monkeypatch):
    report = _exercise(monkeypatch, [1, 2, 5, 6, OSError("clock"), 9], stop="split").snapshot()
    assert report["experiment"]["raised"] is True
    assert report["data_stages"] == [
        {"stage": "generate", "raised": False, "elapsed_ns": 3},
        {"stage": "split", "raised": True, "elapsed_ns": None},
    ]


def test_default_route_never_enters_a_profile(monkeypatch):
    def unexpected(*args: Any) -> None:
        pytest.fail("default route entered a data observer")

    monkeypatch.setattr(ToyComponentProfile, "data_stage", unexpected)
    profile = _exercise(monkeypatch, [], enabled=False)
    assert profile.snapshot()["data_stages"] == []

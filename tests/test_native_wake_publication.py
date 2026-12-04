"""Scripted owner checks before the separately fixed native execution."""

import json
import sys

import pytest

from scripts import run_native_stream_demo as cli
from src.adapters import native_wake_publication as example
from src.adapters.numpy_learners import BackpropLearner
from src.core.learner_ports import TrainingDiagnostic


@pytest.fixture
def wakes(monkeypatch):
    observed = []

    def scripted_wake(self, features, targets):
        observed.append((features.tolist(), targets.tolist()))
        return TrainingDiagnostic("scripted_no_numeric_work", 0.0)

    monkeypatch.setattr(BackpropLearner, "train_batch", scripted_wake)
    return observed


def test_retains_finite_wakes_and_serves_both_committed_generations(wakes):
    report = example.run_wake_publications()
    assert report["complete"], report["error"]
    assert report["native_updates"] == 2 and report["replay_rows"] == 0
    assert [len(features) for features, _ in wakes] == [4, 4]
    assert all(labels == [[0], [0], [1], [1]] for _, labels in wakes)
    assert [row["publication"]["generation"] for row in report["phases"]] == [1, 2]
    assert all(
        row["polls"][1]["training"]["deferred_reason"] == "serving_active"
        for row in report["phases"]
    )
    assert [row["observed_generation"] for row in report["serving"]] == [0, 1, 1, 1, 2, 2]
    assert report["lifetime_actions"]["decisions_attempted"] == 6
    assert report["lifetime_actions"]["wake_admissions"] == 2
    assert report["stale_observation"]["version"] == "actor-initial"
    assert report["source_unchanged"] and report["old_cursor_unchanged"]
    assert report["quota_refusal"] == "adaptation decision quota exhausted"


def test_guard_refusal_keeps_first_paid_prefix_and_original_serving_version(monkeypatch, wakes):
    from dataclasses import replace

    monkeypatch.setattr(example, "POLICY", replace(example.POLICY, max_resource_bytes=0))
    report = example.run_wake_publications()
    assert not report["complete"]
    assert report["native_updates"] == len(wakes) == 1
    assert report["lifetime_actions"]["decisions_attempted"] == 3
    assert len(report["phases"]) == len(report["serving"]) == 1
    assert report["serving"][0]["actor_version"] == "actor-initial"
    assert report["phases"][0]["guard"]["decision"]["reasons"] == ("resource",)
    assert report["phases"][0]["publication"] is None


def test_cli_retains_partial_output_and_nonzero_exit(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "run_wake_publications", lambda seed: {"seed": seed, "complete": False}
    )
    monkeypatch.setattr(sys, "argv", ["demo", "--scenario", "finite-wake-publication"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 1
    assert json.loads(capsys.readouterr().out) == {"seed": 23, "complete": False}


def test_refuses_an_unfrozen_seed_without_building_learner(monkeypatch):
    monkeypatch.setattr(example, "_source", lambda: pytest.fail("unfrozen seed built a learner"))
    with pytest.raises(ValueError, match="fixed seed"):
        example.run_wake_publications(24)

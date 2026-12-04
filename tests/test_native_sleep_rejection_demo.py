"""Run the sleep rejection workflow with fixture state and preserve paid failures."""

import json
import sys
from typing import Any

import numpy as np
import pytest

from scripts import run_native_stream_demo as cli
from src.adapters import native_sleep_rejection_demo as demo
from src.core.actor_ports import ConsolidatedState
from src.core.learner_ports import TrainingDiagnostic


@pytest.mark.parametrize("fault", [False, True])
def test_sleep_rejection_uses_paid_original_quota_and_stable_serving(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fault: bool
) -> None:
    native_inputs: list[int] = []
    sampler = demo.ProcessRssSampler
    monkeypatch.setattr(
        demo,
        "ProcessRssSampler",
        lambda interval_seconds: sampler(
            interval_seconds=interval_seconds, read_rss_bytes=lambda: 32 * 1024**2
        ),
    )

    class Learner:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.state = 0

        def fork(self) -> "Learner":
            owner = Learner()
            owner.state = self.state
            return owner

        def snapshot_state(self) -> int:
            return self.state

        def restore_state(self, state: int) -> None:
            self.state = state

        def train_batch(self, features: Any, targets: Any) -> TrainingDiagnostic:
            assert len(features) == len(targets) == 2
            self.state += 1
            return TrainingDiagnostic("literal_wake", 0.5)

        def predict(self, features: Any) -> Any:
            assert self.state == 0 and len(features) == 1
            return np.array([[0.25]])

        def prepare_component_sleep(self, state: int) -> ConsolidatedState[int]:
            native_inputs.append(state)
            if fault:
                raise RuntimeError("fixture preparation error")
            return ConsolidatedState(state + 100, TrainingDiagnostic("literal_sleep", 1.0))

    monkeypatch.setattr(demo, "CircadianPredictiveCodingNetwork", lambda *a, **k: object())
    monkeypatch.setattr(demo, "CircadianLearner", Learner)
    monkeypatch.setattr(
        sys, "argv", ["run_native_stream_demo", "--scenario", "sleep-rejection-soak"]
    )
    if fault:
        with pytest.raises(SystemExit) as stopped:
            cli.main()
        assert stopped.value.code == 1
    else:
        cli.main()
    report = json.loads(capsys.readouterr().out)
    if fault:
        assert report["complete"] is False
        assert report["reason"] == "RuntimeError: fixture preparation error"
        assert report["charged_wakes"] == 1
        assert native_inputs == [1]
        assert report["native_preparations"] == [{"completed": False}]
        assert report["sleep_requests"] == [{"event": "sleep-0", "outcome": "incomplete"}]
        assert report["serving_reads"] == []
        return
    assert report["complete"] is True
    assert native_inputs == [1, 1]
    assert report["charged_wakes"] == 2
    assert report["committed_sleeps"] == 0
    assert [wake["applied_at"] for wake in report["wake_receipts"]] == [2, 5]
    assert [row["outcome"] for row in report["sleep_requests"]] == ["prepared_then_refused"] * 2 + [
        "attempt_quota"
    ] * 62
    assert {row["version"] for row in report["serving_reads"]} == {"actor-0"}
    assert len(report["serving_reads"]) == 65
    assert report["source_unchanged"] and report["actor_unchanged"]

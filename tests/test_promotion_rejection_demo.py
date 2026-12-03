"""Real native fault injection and the public CLI scenario selection."""

import json
from pathlib import Path
import subprocess
import sys
from typing import cast

import pytest

from scripts.run_native_stream_demo import main
from src.adapters import promotion_rejection_demo as rejection_demo
from src.adapters.promotion_rejection_demo import run_rejection_demo


def assert_rejection(report: dict) -> None:
    assert report["protocol_id"] == "native_promotion_rejection_v1"
    assert report["scope"] == "integration_fault_injection"
    assert report["seed"] == 23 and report["method"] == "backprop"
    assert report["completed_updates"] == 1
    assert report["guard_roles"] == ["inner_guard", "inner_guard"]
    guard = report["guard_report"]
    assert guard["decision"]["accepted"] is False
    assert list(guard["decision"]["reasons"]) == ["resource"]
    assert guard["policy"]["max_resource_bytes"] == 0
    assert guard["evidence"]["candidate_resource_bytes"] > 0
    assert guard["evidence"]["numerically_valid"] is True
    assert guard["evidence"]["actions_safe"] is True
    assert list(guard["candidate_revision"]) == [1, 0, 0]
    training = {tuple(key) for key in guard["training_ids"]}
    new = {tuple(key) for key in guard["new_guard_keys"]}
    old = {tuple(key) for key in guard["old_guard_keys"]}
    assert training == {("train", "s0")}
    assert not (training & new or training & old or new & old)
    assert all(tick <= guard["assessed_at"] for tick in guard["label_arrivals"])
    assert guard["actor_snapshot_digest"] != guard["candidate_snapshot_digest"]
    assert report["serving_unchanged"] is True
    assert report["actor_version_before"] == report["actor_version_after"] == "actor-0"
    assert report["actor_predictions_before"] == report["actor_predictions_after"]
    assert report["cache_hit_after"] is True


def test_should_expose_native_rejection_with_disjoint_guards_and_unchanged_serving() -> None:
    assert_rejection(run_rejection_demo())


def test_should_run_rejection_scenario_through_existing_cli() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_native_stream_demo",
            "--scenario",
            "promotion-rejection",
            "--seed",
            "23",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert completed.stderr == ""
    assert_rejection(json.loads(completed.stdout))


@pytest.mark.parametrize("seed", [True, -1, 1.5, 2**32])
def test_should_refuse_invalid_seed(seed: object) -> None:
    with pytest.raises(ValueError, match="seed"):
        run_rejection_demo(cast(int, seed))


def test_should_keep_serving_through_repeated_rejections(monkeypatch, capsys):
    monkeypatch.setattr(rejection_demo, "SOAK_PHASE_UPDATES", 2)
    monkeypatch.setattr(sys, "argv", ["demo", "--scenario", "promotion-rejection-soak"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["complete"], report["error"]
    assert report["completed_updates"] == report["budget_limits"]["max_training_updates"] == 6
    assert report["replay_rows"] == 0
    assert report["regular_requests"] == dict(attempted=12, returned=12)
    assert report["request_latency"]["cache_miss"]["returns"] == 6
    assert report["request_latency"]["cache_hit"]["returns"] == 6
    for index, row in enumerate(report["trials"]):
        first, last = row["serve"]
        assert row["label_tick"] == row["observation_tick"] + 1
        assert row["guard_preserved_serving"] and row["guard_refusal"]["reasons"] == ["resource"]
        assert row["guard_refusal"]["wake_updates"] == index + 1
        assert first["prediction"] == last["prediction"]
        assert first["cache_entries"] <= 2 and last["cache_entries"] <= 2
        assert first["generation"] == last["generation"] == 0
        assert not first["cache_hit"] and last["cache_hit"]
    scores = report["phase_scores"]
    assert [s["phase"] for s in scores] == ["A", "B", "A-return"]
    assert all(s["rows"] == 4 and s["serving"][0]["returned"] for s in scores)
    assert scores[0]["predictions"]["deployed"] == scores[-1]["predictions"]["deployed"]
    assert (
        scores[0]["predictions"]["private_candidate"]
        != scores[-1]["predictions"]["private_candidate"]
    )


def test_should_keep_paid_prefix_when_next_guard_breaks(monkeypatch, capsys):
    monkeypatch.setattr(rejection_demo, "SOAK_PHASE_UPDATES", 2)
    calls = 0
    prepare = rejection_demo.ServingPromotionController.prepare

    def interrupted(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected guard interruption")
        return prepare(self, *args, **kwargs)

    monkeypatch.setattr(rejection_demo.ServingPromotionController, "prepare", interrupted)
    monkeypatch.setattr(sys, "argv", ["demo", "--scenario", "promotion-rejection-soak"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["complete"] and "injected guard interruption" in report["error"]
    assert report["completed_updates"] == calls == len(report["trials"]) == 2
    assert report["regular_requests"] == dict(attempted=3, returned=3)
    assert report["trials"][0]["guard_preserved_serving"]
    last = report["trials"][1]
    assert last["train_returned_rows"] == 2
    assert last["guard_attempted"] and last["guard_refusal"] is None
    assert len(last["serve"]) == 1 and report["phase_scores"] == []

"""Verify the loss-only comparison replays #675 before evaluating either arm."""

from hashlib import sha256

import pytest

from scripts import run_minigrid_turn_transfer as study


def test_balanced_reuses_the_whole_distractor_schedule(monkeypatch):
    p = study.describe(distractors=True)
    info = study.describe(balanced=True)
    assert info["study"] == "R4.2-677" and info["heads"] == ("distractor", "balanced")
    assert "forward_reference" not in info
    assert info["distractor_reference"] == study.movement.DISTRACTOR
    for key in (
        "limits",
        "probes",
        "returns",
        "train",
        "seeds",
        "partitions",
        "reference",
        "camera",
    ):
        assert info[key] == p[key]
    for key in ("modes", "interventions"):
        assert info[key] == dict(distractor=p[key]["forward"], balanced=p[key]["distractor"])
    with pytest.raises(ValueError, match="choose one"):
        study.describe(balanced=True, distractors=True)

    def stop():
        raise RuntimeError("before training")

    monkeypatch.setattr(study, "require_torch", stop)
    report = study.run(balanced=True)
    assert report["status"] == "incomplete" and "scores" not in report
    assert "before training" in report["reason"] and len(report["gate_work"]) == 4


def test_previous_distractor_hash_and_budget_are_required(monkeypatch):
    info = study.describe(balanced=True)
    fits = {
        f"{split}_{name}": {
            seed: dict(
                weights=name,
                gate_weights=name,
                parameters=4032,
                examples=240,
                gate_examples=240,
                gate_updates=96,
                updates=192,
            )
            for seed in study.SEEDS
        }
        for split in info["partitions"]
        for name in info["heads"]
    }
    report = dict(protocol=info, fits=fits, backbone={i: dict(weights="base") for i in study.SEEDS})
    monkeypatch.setattr(study, "GATE_REFERENCE", sha256(b"base" * 12).hexdigest())
    monkeypatch.setattr(study.movement, "DISTRACTOR", sha256(b"distractor" * 24).hexdigest())
    study._verify_gates(report, forward=True)
    fits["repeated_balanced"][65]["gate_updates"] += 1
    with pytest.raises(ValueError, match="gate_updates"):
        study._verify_gates(report, forward=True)
    fits["alternating_distractor"][75]["weights"] = "drift"
    with pytest.raises(ValueError, match="differs from #675"):
        study._verify_gates(report, forward=True)

"""Verify matched exposure, control identity and ignored visual evidence without resets."""

from hashlib import sha256

import pytest

from scripts import run_minigrid_turn_transfer as study
from test_minigrid_late_view import _scene
from test_minigrid_forward_gate import _blank


def test_replay_and_four_unseen_delays(monkeypatch):
    prior = study.describe(forward=True)
    info = study.describe(distractors=True)
    assert info["study"] == "R4.2-675"
    for key in ("train", "seeds", "partitions", "reference", "returns"):
        assert info[key] == prior[key]
    assert info["heads"] == ("forward", "distractor") and "cycled_reference" not in info
    assert info["limits"] == dict(prior["limits"], resets=32328, steps=668544)
    assert prior["probes"].items() <= info["probes"].items()
    new = set(info["probes"]).difference(prior["probes"])
    assert new == {f"switch_w2_d{i}" for i in range(2, 6)}
    assert len({pair for batch in info["probes"].values() for pair in batch}) == 480
    late = {g for g, v in info["returns"].items() if v["north"] > 6}
    affected = late | {f"switch_w2_d{i}" for i in range(1, 7)}
    for group in info["probes"]:
        assert info["modes"]["forward"][group] == ("intact",)
        expected = ("intact", "swapped", "forget") if group in affected else ("intact",)
        assert info["modes"]["distractor"][group] == expected
    with pytest.raises(ValueError, match="choose one"):
        study.describe(distractors=True, forward=True)

    def stop():
        raise RuntimeError("abort before training")

    monkeypatch.setattr(study, "require_torch", stop)
    report = study.run(distractors=True)
    assert report["status"] == "incomplete" and "scores" not in report
    assert "abort before training" in report["reason"] and len(report["gate_work"]) == 4


def test_exact_forward_control_and_equal_fit(monkeypatch):
    info = study.describe(distractors=True)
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
    monkeypatch.setattr(study.movement, "FORWARD", sha256(b"forward" * 24).hexdigest())
    study._verify_gates(report, forward=True)
    fits["alternating_distractor"][64]["parameters"] += 1
    with pytest.raises(ValueError, match="parameters"):
        study._verify_gates(report, forward=True)
    fits["alternating_distractor"][64]["parameters"] -= 1
    fits["repeated_forward"][75]["weights"] = "drift"
    with pytest.raises(ValueError, match="differs from #672"):
        study._verify_gates(report, forward=True)


def test_post_close_audit_keeps_ignored_and_used_views_only_through_choice():
    views = (
        _scene(3, door=(2, 0)),
        _blank(_scene(3)),
        _scene(3, door=(4, 2)),
        _scene(3, door=(3, 5)),
    )
    trace = tuple((obs, 2, 0.0) for obs in views)
    row = dict(closed=False, headings=[0, 0, 0], signals=[(2, 2)])
    with pytest.raises(ValueError, match="closed"):
        study.movement.audit_crossing(trace, row)
    row["closed"] = True
    study.movement.audit_crossing(trace, row)
    assert row["door_views"] == [(0, 4), (2, 16)]

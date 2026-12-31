"""Freeze the forward study's comparisons without launching native episodes."""

from hashlib import sha256

import pytest

from scripts import run_minigrid_turn_transfer as study


def test_forward_schedule_and_budget(monkeypatch):
    info = study.describe(forward=True)
    prior = study.describe(exit_delay=True)
    for key in ("train", "partitions", "reference", "cycled_reference", "seeds"):
        assert info[key] == prior[key]
    assert info["heads"] == ("cycled", "forward")
    assert info["limits"] == dict(prior["limits"], resets=24648, steps=526464, seconds=1800)
    probes = info["probes"]
    assert len(probes) == 23 and len(probes["narrow"]) == 64
    assert len({pair for group in probes.values() for pair in group}) == 416
    assert set(prior["probes"]) == {pair for k in prior["returns"] for pair in probes[k]}
    late = {k for k, v in info["returns"].items() if v["north"] > 6}
    assert len(late) == 6
    for group in probes:
        assert info["modes"]["cycled"][group] == ("intact",)
        expected = ("intact", "swapped", "forget") if group in late else ("intact",)
        assert info["modes"]["forward"][group] == expected
    with pytest.raises(ValueError, match="choose one"):
        study.describe(forward=True, exit_delay=True)

    def stop():
        raise RuntimeError("abort before training")

    monkeypatch.setattr(study, "require_torch", stop)
    report = study.run(forward=True)
    assert report["status"] == "incomplete" and "scores" not in report
    assert "abort before training" in report["reason"] and len(report["gate_work"]) == 4


def test_forward_requires_exact_control_and_equal_work(monkeypatch):
    info = study.describe(forward=True)
    fields = ("parameters", "examples", "gate_examples", "gate_updates", "updates")
    fits = {
        f"{split}_{name}": {
            seed: dict(weights=name, gate_weights=name, **dict.fromkeys(fields, 1))
            for seed in study.SEEDS
        }
        for split in info["partitions"]
        for name in info["heads"]
    }
    report = dict(protocol=info, fits=fits, backbone={i: dict(weights="base") for i in study.SEEDS})
    monkeypatch.setattr(study, "GATE_REFERENCE", sha256(b"base" * 12).hexdigest())
    monkeypatch.setattr(study.delays, "CYCLED", sha256(b"cycled" * 24).hexdigest())
    study._verify_gates(report, forward=True)
    candidate = fits["repeated_forward"][75]
    for field in fields:
        candidate[field] = 2
        with pytest.raises(ValueError, match=field):
            study._verify_gates(report, forward=True)
        candidate[field] = 1
    fits["alternating_cycled"][69]["weights"] = "drift"
    with pytest.raises(ValueError, match="differs"):
        study._verify_gates(report, forward=True)

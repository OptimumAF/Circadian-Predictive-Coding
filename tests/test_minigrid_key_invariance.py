"""Control identity, exact work and post-close key diagnostics without simulator access."""

from hashlib import sha256

import pytest

from scripts import minigrid_key_invariance as keys
from scripts import run_minigrid_turn_transfer as study
from test_minigrid_exit_factors import backbone
from test_minigrid_exit_gate import _demo


def test_cycle_schedule_and_incomplete_work(monkeypatch):
    old = study.describe(learn_gate=True)
    info = study.describe(cycle_keys=True)
    assert info["study"] == "R4.2-666"
    for field in ("partitions", "train", "probes", "lengths", "seeds"):
        assert info[field] == old[field]
    assert info["heads"] == ("learned", "cycled")
    assert (
        info["narrow_interventions"]
        == info["interventions"]
        == {"learned": ("intact",), "cycled": ("intact", "early", "swapped", "forget")}
    )
    assert info["limits"] == dict(
        old["limits"],
        resets=72 + 24 * 5 * (64 + 128),
        steps=72 * 16 + 24 * 5 * (64 * 16 + 2528),
        report_bytes=48 * 1024**2,
    )
    with pytest.raises(ValueError):
        study.describe(cycle_keys=True, learn_gate=True)

    def stop():
        raise RuntimeError("abort")

    monkeypatch.setattr(study, "require_torch", stop)
    report = study.run(cycle_keys=True)
    assert report["status"] == "incomplete" and "scores" not in report
    assert len(report["gate_work"]) == 4
    assert all(w == dict(attempted=0, updates=0) for w in report["gate_work"].values())


def test_preflight_rejects_control_drift_and_unmatched_work(monkeypatch):
    info = study.describe(cycle_keys=True)
    fits = {
        f"{s}_{name}": {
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
        for s in info["partitions"]
        for name in info["heads"]
    }
    report = dict(
        protocol=info, backbone={seed: dict(weights="frozen") for seed in study.SEEDS}, fits=fits
    )
    monkeypatch.setattr(study, "GATE_REFERENCE", sha256(b"frozen" * 12).hexdigest())
    monkeypatch.setattr(keys, "CONTROL", sha256(b"learned" * 24).hexdigest())
    study._verify_gates(report, cycle_keys=True)
    fits["repeated_cycled"][75]["parameters"] += 1
    with pytest.raises(ValueError, match="parameters"):
        study._verify_gates(report, cycle_keys=True)
    fits["repeated_learned"][75]["weights"] = "changed"
    with pytest.raises(ValueError, match="control differs"):
        study._verify_gates(report, cycle_keys=True)


def test_diagnostics_use_only_closed_approaches_and_preserve_gate_state():
    torch = pytest.importorskip("torch")
    model = keys.CycledRecall(backbone(), seed=69)
    before = model.digest()
    trace = _demo(*study.TRAIN[1])
    row: study.Row = dict(closed=False, reached=False, headings=[0] * 10)
    with pytest.raises(ValueError, match="closed"):
        keys.audit_keys(trace, row, model)
    row["closed"] = True
    keys.audit_keys(trace, row, model)
    assert "key_audit" not in row
    row["reached"] = True
    keys.audit_keys(trace, row, model)
    data = row["key_audit"]
    assert data["frame"] == 7
    frames = keys.Frames()
    for obs, _, _ in trace[:8]:
        pair = frames(obs)
    assert data["keys"] == pair[0][14:17] and any(data["keys"])
    with torch.no_grad():
        x = torch.tensor(pair)
        for i, observed in enumerate(data["scores"]):
            shifted = x.clone()
            shifted[:, 14:17] = x[:, 14:17].roll(i, dims=-1)
            assert observed == model.gate(shifted).flatten().tolist()
    assert model.digest() == before

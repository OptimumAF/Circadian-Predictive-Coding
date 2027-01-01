"""Verify both frozen policies and crossed decoy schedule without native trials."""

from hashlib import sha256
import json

import pytest

from scripts import minigrid_combined_probes as combined
from scripts import run_minigrid_turn_transfer as study
from src.core.minigrid_key_door import predefined_two_decoy_probe_layouts
from test_minigrid_forward_gate import _blank
from test_minigrid_late_view import _scene


def test_both_models_face_each_condition_without_reusing_a_regression_room(capsys):
    assert study.main(["--two-decoys", "--describe"]) == 0
    info = study.describe(two_decoys=True)
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(info))
    old = study.describe(junction=True)
    assert info["study"] == "R4.2-702"
    assert info["junction_reference"] == combined.JUNCTION
    assert {k for k in old if old[k] != info[k]} == {
        "study",
        "modes",
        "probes",
        "returns",
        "limits",
    }
    assert info["limits"] == dict(old["limits"], resets=9288, steps=240768)
    assert len(info["probes"]) == 6
    pairs = {p for batch in info["probes"].values() for p in batch}
    assert len(pairs) == 96
    assert pairs.isdisjoint(p for batch in old["probes"].values() for p in batch)
    for group, batch in info["probes"].items():
        assert len(batch) == 16
        assert info["modes"]["balanced"][group] == ("intact",)
        assert info["modes"]["junction"][group] == ("intact", "swapped", "forget")
        assert info["returns"][group] == dict(
            width=4,
            north=7,
            cue_delay=2,
            actions=26,
            decoy_side={"n": 0, "l": -1, "r": 1}[group[-3]],
            crossing=group[-1] == "d",
        )
    with pytest.raises(ValueError, match="choose one"):
        study.describe(junction=True, two_decoys=True)


def test_junction_drift_refuses_probes_even_with_exact_balanced_control(monkeypatch):
    info = study.describe(two_decoys=True)
    fits = {
        f"{split}_{head}": {
            seed: dict(
                weights=f"{head}{seed}",
                parameters=4032,
                examples=240,
                gate_examples=240,
                gate_updates=96,
                updates=192,
            )
            for seed in study.SEEDS
        }
        for split in info["partitions"]
        for head in info["heads"]
    }
    for name in info["heads"]:
        ordered = "".join(f"{name}{i}" for i in study.SEEDS) * 2
        monkeypatch.setattr(combined, name.upper(), sha256(ordered.encode()).hexdigest())
    report = dict(protocol=info, fits=fits, backbone={s: dict(weights="a") for s in study.SEEDS})
    monkeypatch.setattr(study, "GATE_REFERENCE", sha256(b"a" * 12).hexdigest())
    study._verify_gates(report, forward=True)
    assert report["junction_digest"] == combined.JUNCTION
    assert report["balanced_digest"] == combined.BALANCED
    fits["repeated_junction"][75]["weights"] = "drift"
    with pytest.raises(ValueError, match="#692"):
        study._verify_gates(report, forward=True)
    fits["alternating_balanced"][64]["weights"] = "drift"
    with pytest.raises(ValueError, match="#677"):
        study._verify_gates(report, forward=True)


def test_check_both_lock_views_only_when_reached():
    room = predefined_two_decoy_probe_layouts()[24]
    blank = (_blank(_scene(3)), 2, 0.0)
    lock = (_scene(3, door=(2, 2)), 2, 0.0)
    trace = (lock,) * 2 + (blank,) * 8 + (lock,)
    row: study.Row = dict(closed=True, turned=True, second=False, reached=False, headings=[0] * 11)
    combined.audit(trace, row, room)
    assert row["door_views"] == [(0, 4), (1, 4), (10, 4)]
    with pytest.raises(ValueError, match="initial door"):
        combined.audit((blank,) + trace[1:], row, room)
    with pytest.raises(ValueError, match="second decoy"):
        combined.audit(trace[:-1] + (blank,), row, room)
    row["turned"] = False
    combined.audit(trace[:2], row, room)
    assert "first_visible" not in row

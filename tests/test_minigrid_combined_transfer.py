"""Check frozen replay accounting and public evidence without native episodes."""

from hashlib import sha256

import pytest

from scripts import run_minigrid_turn_transfer as study
from scripts import minigrid_combined_probes as combined
from src.core.minigrid_key_door import predefined_combined_probe_layouts
from test_minigrid_forward_gate import _blank
from test_minigrid_late_view import _scene


def test_combined_study_preserves_fits_and_replaces_every_route(monkeypatch):
    prior = study.describe(balanced=True)
    info = study.describe(combined=True)
    assert info["study"] == "R4.2-680"
    for key in (
        "train",
        "seeds",
        "partitions",
        "heads",
        "reference",
        "distractor_reference",
        "interventions",
        "camera",
        "training_variants",
    ):
        assert info[key] == prior[key]
    assert info["balanced_reference"] == combined.BALANCED
    assert info["limits"] == dict(prior["limits"], resets=18504, steps=452736, steps_per_episode=26)
    assert len(info["probes"]) == len(info["returns"]) == 12
    pairs = {pair for batch in info["probes"].values() for pair in batch}
    assert len(pairs) == 192
    assert pairs.isdisjoint(pair for batch in prior["probes"].values() for pair in batch)
    assert {(v["cue_delay"], v["north"], v["decoy_side"]) for v in info["returns"].values()} == {
        (d, n, side) for d in (3, 4) for n in (7, 9) for side in (-1, 0, 1)
    }
    for name, conditions in info["interventions"].items():
        assert info["modes"][name] == dict.fromkeys(info["probes"], conditions)
    with pytest.raises(ValueError, match="choose one"):
        study.describe(combined=True, balanced=True)

    def stop():
        raise RuntimeError("stop before training")

    monkeypatch.setattr(study, "require_torch", stop)
    report = study.run(combined=True)
    assert "stop before training" in report["reason"]
    assert report["status"] == "incomplete" and "scores" not in report


def test_drift_in_either_policy_blocks_probing(monkeypatch):
    info = study.describe(combined=True)
    fits = {
        f"{split}_{name}": {
            seed: dict(
                weights=name,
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
    monkeypatch.setattr(combined, "BALANCED", sha256(b"balanced" * 24).hexdigest())
    study._verify_gates(report, forward=True)
    combined.verify_balanced(report)
    fits["repeated_balanced"][75]["weights"] = "drift"
    with pytest.raises(ValueError, match="#677"):
        combined.verify_balanced(report)
    fits["alternating_distractor"][64]["weights"] = "drift"
    with pytest.raises(ValueError, match="distractor control"):
        study._verify_gates(report, forward=True)


@pytest.mark.parametrize("index", [0, 8, 16, 48, 80, 88])
def test_first_return_view_is_distinct_from_decoy_and_excluded_from_prefix(index):
    room = predefined_combined_probe_layouts()[index]
    start = room.start_row - room.branch_row + 9
    choice = start + room.corner_row - room.exit_row
    visible = choice - 6
    blank = _blank(_scene(3))
    early = _scene(3, door=(3 + room.decoy_side, 2)) if room.decoy_side else blank
    prefix = [(early, 2, 0.0)] + [(blank, 2, 0.0)] * (visible - 1)
    hashes = set()
    for target in (0, 1):
        trace = tuple(
            prefix + [(_scene(3, door=(2 + 2 * target, 0)), 2, 0.0)] * (choice - visible + 1)
        )
        row: study.Row = dict(
            closed=True, reached=True, second=True, headings=[0] * len(trace), target_choice=target
        )
        combined.audit(trace, row, room)
        assert row["return_start"] == start and row["first_visible"] == visible
        assert row["door_views"][0][0] == (0 if room.decoy_side else visible)
        hashes.add(row["prefix_sha256"])
        changed = tuple([(early, 1, 0.0)] + list(trace[1:]))
        combined.audit(changed, row, room)
        assert row["prefix_sha256"] not in hashes
        row["target_choice"] = 1 - target
        with pytest.raises(ValueError, match="first view"):
            combined.audit(trace, row, room)
    assert len(hashes) == 1
    row.update(second=False, reached=False, closed=False)
    with pytest.raises(ValueError, match="closed"):
        combined.audit(trace, row, room)
    failed: study.Row = dict(closed=True, second=False, reached=False, headings=[0])
    combined.audit(trace[:1], failed, room)
    assert "first_visible" not in failed and "prefix_sha256" in failed
    wrong = _scene(3, door=(3, 2))
    with pytest.raises(ValueError, match="decoy"):
        combined.audit(((wrong, 2, 0.0),), failed, room)

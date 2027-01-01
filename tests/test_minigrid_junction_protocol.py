"""Freeze the junction comparison and controls without opening a native room."""

from hashlib import sha256

import pytest

from scripts import minigrid_combined_probes as composite
from scripts import run_minigrid_turn_transfer as study


def test_junction_replays_post_pickup_routes_and_only_matched_early_controls():
    prior = study.describe(post_pickup=True)
    early = study.describe(combined=True)
    info = study.describe(junction=True)
    assert info["study"] == "R4.2-692"
    assert info["heads"] == ("balanced", "junction")
    assert "distractor_reference" not in info
    assert info["balanced_reference"] == composite.BALANCED
    for key in ("train", "partitions", "seeds", "reference", "camera", "gate_updates_per_fit"):
        assert info[key] == prior[key]
    trials = composite.junction_batches(study.PROBES)
    controls = {"switch_c7_d3_n", "switch_c7_d3_l", "switch_c7_d3_r"}
    assert set(trials) == set(prior["probes"]) | controls | {"narrow"}
    assert trials["narrow"] == study.PROBES
    assert len(info["probes"]["narrow"]) == 64
    assert len({pair for batch in info["probes"].values() for pair in batch}) == 208
    assert info["returns"] == {
        **prior["returns"],
        **{group: early["returns"][group] for group in controls},
    }
    for group, batch in trials.items():
        pairs = [(r.context, cue) for _, r, cue in batch]
        assert info["probes"][group] == pairs
        if group != "narrow":
            source = early if group in controls else prior
            assert pairs == source["probes"][group]
    with pytest.raises(ValueError, match="junction probe schedule"):
        composite.junction_batches(study.PROBES[:-1] + study.PROBES[:1])
    with pytest.raises(ValueError, match="choose one"):
        study.describe(post_pickup=True, junction=True)


def test_junction_interventions_and_costs_are_scoped_to_the_actual_batches():
    prior = study.describe(post_pickup=True)
    info = study.describe(junction=True)
    assert info["interventions"] == dict(
        balanced=("intact",), junction=("intact", "swapped", "forget")
    )
    for head in info["heads"]:
        assert set(info["modes"][head]) == set(info["probes"])
        for group, modes in info["modes"][head].items():
            perturb = head == "junction" and group in prior["probes"]
            assert modes == (("intact", "swapped", "forget") if perturb else ("intact",))
    # Each seed and split pays for 4 x 96 post-pickup, 2 x 48 early and 2 x 64 narrow trials.
    # Post-pickup caps are 25, 26 and 26 under each wall condition. Early caps are 23.
    assert info["limits"] == dict(prior["limits"], resets=14664, steps=339840)
    assert study.describe(post_pickup=True) == prior


def test_junction_rejects_balanced_control_drift_before_probing(monkeypatch):
    info = study.describe(junction=True)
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
    monkeypatch.setattr(composite, "BALANCED", sha256(b"balanced" * 24).hexdigest())
    study._verify_gates(report, forward=True)
    assert report["balanced_digest"] == composite.BALANCED
    fits["repeated_junction"][75]["gate_examples"] += 1
    with pytest.raises(ValueError, match="gate_examples"):
        study._verify_gates(report, forward=True)
    fits["repeated_junction"][75]["gate_examples"] -= 1
    fits["alternating_balanced"][64]["weights"] = "drift"
    with pytest.raises(ValueError, match="differs from #677"):
        study._verify_gates(report, forward=True)

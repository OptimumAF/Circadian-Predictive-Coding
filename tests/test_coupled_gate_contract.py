"""Static declarations and symbolic batch labels only. No learner or data execution."""

from dataclasses import replace

import pytest

from scripts import check_coupled_gate_contract as check


def test_the_control_counts_real_chemistry_without_observations_or_learner_calls(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("the audit must stop at configuration and integer formulas")

    for name in ("run", "build_stream", "_new_model", "_evaluate", "_train", "predict_coupled"):
        monkeypatch.setattr(check.pilot, name, deny)

    report = check.audit()
    assert report["pair"] == ("neutral_cpc", "gated_cpc")
    assert report["seeds"] == 3
    assert report["per_owner"] == dict(
        trainable_scalars=149, wake_vector_scalars=16, wake_counters=1
    )
    assert report["per_arm_per_seed"] == dict(
        updates=18,
        row_uses=144,
        dense_macs=328320,
        activity_inputs=1152,
        chemistry_lanes=144,
        exp_and_clip_lanes=144,
        gated_gradient_entries=2016,
    )
    assert "symbolic" in str(report["scope"])


def test_source_drift_is_not_a_matching_certificate(tmp_path):
    with pytest.raises(FileNotFoundError):
        check.check_sources(tmp_path)
    path = tmp_path / "scripts/run_coupled_dense_work.py"
    path.parent.mkdir()
    path.write_text("# altered schedule", encoding="utf-8")
    with pytest.raises(ValueError, match="source review"):
        check.check_sources(tmp_path)


def test_missing_duplicate_or_aliased_arm_and_different_start_are_refused():
    arms = check.symbolic_arms()
    first, second = arms[:2]
    for invalid in (arms[:-1], (first, first, *arms[2:]), tuple(reversed(arms))):
        with pytest.raises(ValueError, match="seed/arm"):
            check.check_pairing(invalid)
    with pytest.raises(ValueError, match="owners"):
        check.check_pairing((first, replace(second, owner=first.owner), *arms[2:]))
    with pytest.raises(ValueError, match="parameter tokens"):
        check.check_pairing((first, replace(second, initial_token="other"), *arms[2:]))
    with pytest.raises(ValueError, match="parameter tokens"):
        check.check_pairing(tuple(replace(arm, initial_token="same") for arm in arms))


@pytest.mark.parametrize("offset", [0, 6, 12, 17])
@pytest.mark.parametrize(
    "change",
    [
        dict(context="other"),
        dict(role="heldout"),
        dict(batch_token="other-labels"),
        dict(committed=False),
        dict(committed=1),
        dict(policy="adaptive"),
        dict(latent_steps=3),
        dict(latent_steps=4.0),
        dict(chemistry_updates=0),
        dict(chemistry_updates=True),
        dict(gate_applications=0),
        dict(gate_applications=True),
    ],
)
def test_a_mismatched_wake_fails_at_every_phase(offset, change):
    arms = check.symbolic_arms()
    events = list(arms[-1].updates)
    events[offset] = replace(events[offset], **change)
    with pytest.raises(ValueError, match="wake work"):
        check.check_pairing((*arms[:-1], replace(arms[-1], updates=tuple(events))))


def test_reordered_repeated_and_partial_batches_are_refused_even_if_both_arms_change():
    arms = check.symbolic_arms()
    a, b, *tail = arms[0].updates
    for updates in ((b, a, *tail), (a, a, *tail), (a, b, *tail, b), (a, b, *tail[:-1])):
        with pytest.raises(ValueError, match="wake work"):
            check.check_pairing(tuple(replace(arm, updates=updates) for arm in arms))


@pytest.mark.parametrize("missing", ["bp", "bp_work", "pc", "neutral_cpc", "gated_cpc"])
def test_selective_omission_of_a_reference_or_method_is_refused(missing, monkeypatch):
    monkeypatch.setattr(check.pilot, "ARMS", tuple(a for a in check.pilot.ARMS if a != missing))
    with pytest.raises(ValueError, match="five historical arms"):
        check.audit()


@pytest.mark.parametrize(
    "key", ["topology", "learning_rate", "inference_rate", "inference_steps", "precisions"]
)
def test_shared_but_wrong_solver_settings_do_not_qualify(key, monkeypatch):
    info = check.pilot.describe()
    info[key] = None
    monkeypatch.setattr(check.pilot, "describe", lambda: info)
    with pytest.raises(ValueError, match="configuration"):
        check.audit()


@pytest.mark.parametrize("gate", ["neutral", "gated"])
@pytest.mark.parametrize(
    "key", ["chemical_decay", "chemical_buildup_rate", "plasticity_sensitivity", "min_plasticity"]
)
def test_only_the_specified_floor_may_differ(gate, key, monkeypatch):
    info = check.pilot.describe()
    info[gate][key] = 0.5
    monkeypatch.setattr(check.pilot, "describe", lambda: info)
    with pytest.raises(ValueError, match="gate floor"):
        check.audit()


@pytest.mark.parametrize("key", ["dense_macs", "rows", "latent_steps", "evaluations", "updates"])
def test_a_mismatched_middle_checkpoint_is_refused_even_if_the_endpoints_match(key, monkeypatch):
    original = check.pilot.work

    def changed(method, updates):
        receipt = original(method, updates)
        if method == "neutral_cpc" and updates == 12:
            receipt[key] -= 1
        return receipt

    monkeypatch.setattr(check.pilot, "work", changed)
    with pytest.raises(ValueError, match="phase 2"):
        check.audit()

"""Tiny matched first-order probe/return fixtures, without simulator or solvers."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from src.adapters import continuous_probe as probe
from src.adapters.continuous_nearest_return import run_return_probe
from src.adapters import numpy_continuous_bc as bp
from src.adapters import numpy_continuous_pc as pc
from src.core.continuous_demonstration import continuous_training_pairs
from src.core.coupled_circadian_predictive_coding import CoupledCircadianConfig
from test_continuous_probe import FAMILIES, assert_state, episode, plan


@pytest.fixture(scope="module")
def sources():
    base = bp.ContinuousBCPolicy(episode().spec, hidden_dim=2, seed=17)
    return {
        "bp": bp.NumpyContinuousBCLearner(base),
        "pc": pc.NumpyContinuousPCLearner(pc.ContinuousPCPolicy(base)),
        "neutral-cpc": pc.NumpyContinuousPCLearner(
            pc.ContinuousPCPolicy(base, circadian=CoupledCircadianConfig.matched_pc_control())
        ),
        "active-cpc": pc.NumpyContinuousPCLearner(
            pc.ContinuousPCPolicy(base, circadian=CoupledCircadianConfig())
        ),
    }


def run(source, *, observer=None, **overrides):
    old = episode()
    options = dict(
        training_readouts=(old,),
        first_order_return=True,
        return_training=old,
        endpoint_observer=observer,
    )
    options.update(overrides)
    return probe.run_continuous_probe(source, plan(), **options)


@pytest.mark.parametrize("family", FAMILIES)
def test_should_return_privately_on_the_original_train_packet(monkeypatch, sources, family):
    source = sources[family].fork()
    before = source.snapshot_state()
    old, fresh = episode(), episode("Ftrain")
    expected = [
        continuous_training_pairs(fresh, role="probe_train"),
        continuous_training_pairs(old, role="train"),
    ]
    phases = []
    updates: list[int] = []
    port = "train_batch" if family == "bp" else "train_batch_with_work"
    native = getattr(type(source), port)

    def counted(owner, features, targets):
        assert owner is not source and len(updates) < 2
        x, y = expected[len(updates)]
        np.testing.assert_array_equal(features, x)
        np.testing.assert_array_equal(targets, y)
        updates.append(len(features))
        return native(owner, features, targets)

    def observe(readout, phase, guard):
        state = readout.snapshot_state()
        guard()
        phases.append((phase, state.completed_updates, state.training_examples))
        assert_state(before, source.snapshot_state())

    def forbidden(*args, **kwargs):
        pytest.fail("first-order return reached a solver")

    monkeypatch.setattr(type(source), port, counted)
    monkeypatch.setattr(np.linalg, "lstsq", forbidden)
    result = run(source, observer=observe)
    assert result["complete"], result["error"]
    assert result["definition"] == "continuous_first_order_return_probe_v1"
    assert phases == [("before_probe", 0, 0), ("after_probe", 1, 2), ("after_return", 2, 4)]
    assert updates == [2, 2]
    assert result["work"]["training_attempts"] == 2
    assert result["work"]["training_rows_attempted"] == 4
    first, returned = result["probe"], result["return_phase"]
    assert returned["definition"] == "continuous_first_order_old_train_return_v1"
    assert first["checkpoints"][-1]["scores"] == returned["checkpoints"][0]["scores"]
    for stage, training in ((first, fresh), (returned, old)):
        assert stage["progress"] == dict(
            updates_completed=1, replay_examples_completed=0, next_tick=2
        )
        receipt = stage["applied_updates"][0]
        assert (receipt["episode_id"], receipt["observed_at"], receipt["applied_at"]) == (
            training.episode_id,
            0,
            1,
        )
        assert stage["events"][0]["deferred_exact"] and stage["events"][0]["success_validated"]
        assert stage["work"]["training_rows_completed"] == 2
        assert stage["work"]["prediction_returns"] == 4
        assert {item["role"] for item in stage["checkpoints"][-1]["scores"].values()} == {
            "train",
            "probe_test",
        }
        if family != "bp":
            assert stage["native_updates"][0]["work"]["published_updates"] == 1
    assert_state(before, source.snapshot_state())


@pytest.mark.parametrize("fault", ["test", "final", "undeclared", "replay", "weights", "flag"])
def test_should_reject_incompatible_return_before_learning(monkeypatch, sources, fault):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid return admitted private learning")

    monkeypatch.setattr(pc.NumpyContinuousPCLearner, "train_batch_with_work", forbidden)
    source = sources["pc"]
    options = {
        "test": {"return_training": replace(episode(), role="probe_test")},
        "final": {"return_training": replace(episode(), role="final_test")},
        "undeclared": {"return_training": episode("B")},
        "replay": {"replay_episodes": (episode(),)},
        "weights": {"return_row_weights": (1.0, 1.0)},
        "flag": {"first_order_return": 1},
    }
    with pytest.raises(ValueError, match="old TRAIN packet|exactly one original"):
        run(source, **options[fault])


@pytest.mark.parametrize("fault", ["solver", "diagnostics", "velocity", "replay", "flag"])
def test_should_refuse_ambiguous_direct_return_requests_before_acquisition(
    monkeypatch, sources, fault
):
    def forbidden(*args, **kwargs):
        pytest.fail("direct return reached acquisition")

    monkeypatch.setattr(probe, "run_continuous_probe", forbidden)
    plan_options: dict[str, dict[str, str | bool]] = {
        "solver": {"optimizer": "full-gauss-newton"},
        "diagnostics": {"diagnostics": True},
        "velocity": {"zero_velocity_control": True},
    }
    replay = (episode(),) if fault == "replay" else ()
    with pytest.raises(ValueError, match="first-order return"):
        run_return_probe(
            sources["bp"],
            plan(**plan_options.get(fault, {})),
            episode(),
            training_readouts=(episode(),),
            first_order_return=1 if fault == "flag" else True,
            replay_episodes=replay,
        )


@pytest.mark.parametrize("failure_phase", ["after_probe", "after_return"])
def test_should_keep_paid_updates_and_stop_after_observer_failure(sources, failure_phase):
    source = sources["active-cpc"].fork()
    before = source.snapshot_state()
    value = plan()
    initial = asdict(value)

    def observer(readout, phase, guard):
        guard()
        if phase == failure_phase:
            raise RuntimeError("scripted readout failure")

    result = probe.run_continuous_probe(
        source,
        value,
        first_order_return=True,
        return_training=episode(),
        training_readouts=(episode(),),
        endpoint_observer=observer,
    )
    assert result["complete"] is False
    acquisition, returned = result["probe"], result["return_phase"]
    assert acquisition["progress"]["updates_completed"] == 1
    assert len(acquisition["applied_updates"]) == 1
    if failure_phase == "after_probe":
        assert returned is None
        failed, attempted_rows = acquisition, 2
    else:
        assert acquisition["complete"] is True
        failed, attempted_rows = returned, 4
    assert failed["complete"] is False and "scripted readout failure" in failed["error"]
    assert failed["progress"]["updates_completed"] == 1
    assert len(failed["applied_updates"]) == len(failed["native_updates"]) == 1
    assert result["work"]["training_rows_attempted"] == attempted_rows
    assert_state(before, source.snapshot_state())
    assert asdict(value) == initial

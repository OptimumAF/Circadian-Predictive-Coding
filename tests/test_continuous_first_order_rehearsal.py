"""First-order old replay and matched current-only exposure through the private runtime."""

from copy import deepcopy
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.adapters import continuous_probe as probe
from src.adapters import numpy_continuous_bc as bp
from src.adapters import numpy_continuous_pc as pc
from src.app.continuous_stream_rehearsal import ContinuousReplayPlan
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.continuous_demonstration import continuous_training_pairs
from src.core.continuous_pc import CONTINUOUS_PC_MIXED_ENERGY_ID
from src.core.learner_ports import TrainingUpdateFailed
from test_continuous_probe import FAMILIES, assert_state
from test_continuous_shared_warm_probe import warm_inputs as warm_inputs


def replay(old):
    return dict(
        replay_plan=ContinuousReplayPlan(1, 2),
        replay_episodes=(old,),
        replay_budget=ToyBudgetSession(ToyExecutionBudget(max_replay_examples=2), lambda: 0.0),
    )


def run(owner, plan, old, family, **options):
    return probe.run_continuous_probe(
        owner,
        plan,
        warm_family=family,
        first_order_return=True,
        training_readouts=(old,),
        return_training=old,
        **options,
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_should_match_updates_and_physical_rows_with_separate_train_replay(
    monkeypatch, warm_inputs, family
):
    owner, prior, old, plan = warm_inputs
    original = owner._state
    old_x, old_y = continuous_training_pairs(old, role="train")
    fresh_x, fresh_y = continuous_training_pairs(plan.training, role="probe_train")
    kind = bp.NumpyContinuousBCLearner if family == "bp" else pc.NumpyContinuousPCLearner
    method = "train_batch" if family == "bp" else "train_batch_with_work"
    native = getattr(kind, method)
    seen: list[int] = []
    authority = replay(old)
    replay_budget = authority["replay_budget"]
    packets = (
        (fresh_x + old_x, fresh_y + old_y),
        (old_x, old_y),
        (fresh_x + fresh_x, fresh_y + fresh_y),
        (old_x, old_y),
    )

    def train(learner, features, targets):
        assert learner is not owner and len(seen) < len(packets)
        expected_features, expected_targets = packets[len(seen)]
        np.testing.assert_array_equal(features, expected_features)
        np.testing.assert_array_equal(targets, expected_targets)
        assert replay_budget.replay_examples_completed == 2
        seen.append(len(features))
        return native(learner, features, targets)

    monkeypatch.setattr(kind, method, train)
    joint = run(owner, plan, old, family, **authority)
    control = run(owner, plan, old, family, current_repeat_indices=(0, 1))
    assert seen == [4, 2, 4, 2]
    for result in (joint, control):
        assert result["complete"], result["error"]
        assert result["work"]["training_attempts"] == 2
        assert result["work"]["training_rows_attempted"] == 6
        assert result["warm_start"]["prior_unchanged"]
        assert result["probe"]["work"]["training_rows_completed"] == 4
        assert result["probe"]["native_updates"][0]["training_rows"] == 4
        assert result["probe"]["events"][0]["deferred_exact"]
        assert result["probe"]["applied_updates"][0]["episode_id"] == plan.training.episode_id
        returned = result["return_phase"]
        assert returned["source_training_examples"] == 4
        assert returned["work"]["training_rows_completed"] == 2
        assert returned["applied_updates"][0]["episode_id"] == old.episode_id
        assert returned["progress"]["replay_examples_completed"] == 0
        assert {item["role"] for item in returned["checkpoints"][-1]["scores"].values()} == {
            "train",
            "probe_test",
        }

    replay_report = joint["probe"]["rehearsal"]
    assert replay_report["charged_exposures"] == replay_budget.replay_examples_completed == 2
    assert [(span["role"], span["start"], span["stop"]) for span in replay_report["row_spans"]] == [
        ("probe_train", 0, 2),
        ("train", 2, 4),
    ]
    assert joint["probe"]["work"]["probe_training_rows_completed"] == 2
    assert joint["probe"]["work"]["replay_rows_completed"] == 2
    assert control["probe"]["work"]["probe_training_rows_completed"] == 4
    assert control["probe"]["work"]["replay_rows_completed"] == 0
    assert control["probe"]["work"]["repeated_current_rows_completed"] == 2
    assert control["probe"]["current_repetition"]["source_row_indices"] == [0, 1]
    assert control["probe"]["current_repetition"]["repeated_exposures_attempted"] == 2
    assert owner._state is original
    assert_state(prior, owner.snapshot_state())


@pytest.mark.parametrize("fault", ["test", "final", "mixed", "invalid_repeat", "spent", "gripper"])
def test_should_refuse_wrong_authority_or_labels_before_any_batch(monkeypatch, warm_inputs, fault):
    owner, prior, old, plan = warm_inputs
    options: dict[str, Any] = replay(old)
    budget = options["replay_budget"]

    def forbidden(*args, **kwargs):
        pytest.fail("invalid first-order batch reached native work")

    monkeypatch.setattr(pc.NumpyContinuousPCLearner, "train_batch_with_work", forbidden)
    if fault in ("test", "final"):
        role = "probe_test" if fault == "test" else "final_test"
        options["replay_episodes"] = (replace(plan.evaluation, role=role),)
    elif fault == "mixed":
        options["current_repeat_indices"] = (0, 1)
    elif fault == "invalid_repeat":
        options = {"current_repeat_indices": (0, 0)}
    elif fault == "spent":
        budget.record_replay(1)
    else:
        row = replace(old.transitions[0], action=(0.1, 0.0, 0.0, 0.5))
        old = replace(old, transitions=(row, *old.transitions[1:]))
        options["replay_episodes"] = (old,)
    with pytest.raises(ValueError):
        run(owner, plan, old, "pc", **options)
    assert budget.replay_examples_completed == (1 if fault == "spent" else 0)
    assert_state(prior, owner.snapshot_state())


def test_should_keep_old_exposure_when_native_probe_fails(monkeypatch, warm_inputs):
    owner, prior, old, plan = warm_inputs
    options = replay(old)
    budget = options["replay_budget"]

    def fail(learner, features, targets):
        assert len(features) == len(targets) == 4
        assert budget.replay_examples_completed == 2
        raise TrainingUpdateFailed(
            "injected private failure", CONTINUOUS_PC_MIXED_ENERGY_ID, {"energy_evaluations": 1}
        )

    monkeypatch.setattr(pc.NumpyContinuousPCLearner, "train_batch_with_work", fail)
    result = run(owner, plan, old, "active-cpc", **options)
    assert result["complete"] is False
    assert result["return_phase"] is None
    failed = result["probe"]
    assert failed["progress"]["updates_completed"] == 0
    assert failed["work"]["training_rows_attempted"] == 4
    assert failed["rehearsal"]["charged_exposures"] == budget.replay_examples_completed == 2
    assert failed["rehearsal"]["native_attempts"] == 1
    assert failed["rehearsal"]["native_returns"] == 0 and failed["rehearsal"]["stopped"]
    assert failed["failed_native_work"] == {"energy_evaluations": 1}
    assert_state(prior, owner.snapshot_state())


@pytest.mark.parametrize("fault", ["edit", "append"])
def test_should_retain_pc_native_work_if_first_post_update_observer_changes_it(
    monkeypatch, warm_inputs, fault
):
    owner, prior, old, plan = warm_inputs
    authority = replay(old)
    native = probe.RecordedContinuousPC.train_batch
    holders: list[list[dict[str, Any]]] = []
    energy_counts: list[int] = []
    damaged = False

    def expose(port, features, targets):
        diagnostic = native(port, features, targets)
        holders.append(port._reports)
        energy_counts.append(port._reports[-1]["work"]["energy_evaluations"])
        return diagnostic

    def change_paid_work():
        nonlocal damaged
        if holders and not damaged:
            damaged = True
            if fault == "edit":
                holders[0][0]["work"]["energy_evaluations"] = 999
            else:
                holders[0].append(deepcopy(holders[0][0]))

    monkeypatch.setattr(probe.RecordedContinuousPC, "train_batch", expose)
    result = run(owner, plan, old, "pc", check_boundary=change_paid_work, **authority)
    assert not result["complete"] and result["return_phase"] is None
    failed = result["probe"]
    assert failed["progress"]["updates_completed"] == 1
    assert len(failed["applied_updates"]) == 1
    assert len(failed["native_updates"]) == 1
    assert len(energy_counts) == 1 and 1 <= energy_counts[0] <= 5
    assert failed["native_updates"][0]["work"]["energy_evaluations"] == energy_counts[0]
    assert failed["rehearsal"]["charged_exposures"] == 2
    message = (
        "paid probe report changed"
        if fault == "edit"
        else "paid native work holder or length changed"
    )
    assert message in failed["error"]
    assert_state(prior, owner.snapshot_state())

"""Exercise renewable candidates through the existing shared action gate."""

from dataclasses import replace
import pickle

import numpy as np
import pytest

from src.adapters.coupled_learners import CoupledLearner
from src.adapters.coupled_renewal_action import RenewalActionLearner
from src.core.coupled_unit_renewal import RenewalPolicy
from src.core.experience import Experience, ExperiencePermissions, LabelArrival
from src.core.learner_ports import TrainingDiagnostic
from src.core.renewable_coupled_predictive_coding import RenewableCoupledPredictiveCodingNetwork
from test_component_sleep_actions import wrapped


def renewal_source():
    # All three units tie after a zero-gradient wake. A wider native allowance
    # makes the one-unit limit imposed by the action observable.
    model = RenewableCoupledPredictiveCodingNetwork(
        2, (3,), seed=17, renewal_policy=RenewalPolicy(1, 0.0, 3)
    )
    learner = CoupledLearner(
        model, learning_rate=0.02, inference_steps=2, inference_learning_rate=0.04
    )
    return RenewalActionLearner(learner)


def arrive(runtime, clock, tick):
    clock.advance_to(tick)
    key = f"row-{tick}"
    runtime.record_experience(
        Experience(
            key,
            "stream",
            tick,
            "actor-0",
            np.zeros((2, 2)),
            "train",
            ExperiencePermissions(training=True),
        )
    )
    clock.advance_to(tick + 1)
    runtime.record_label(
        LabelArrival(f"label-{tick}", key, "stream", tick + 1, "actor-0", np.full((2, 1), 0.5))
    )


def test_deferred_and_empty_events_preserve_eligibility_and_continue_paid_wakes():
    shared, runtime, clock, source, budget, gate = wrapped(source=renewal_source())
    original = pickle.dumps(source.snapshot_state())
    with gate.serving():
        deferred = shared.train_action("sleep")
    assert deferred.training.deferred_reason == "serving_active"
    assert deferred.progress.sleep_admissions == gate.snapshot().admitted_updates == 0
    assert deferred.sleep_receipt is None
    assert runtime.capture_consolidation_cursor().attempted_ids == ()

    empty = shared.train_action("sleep")
    assert empty.sleep_receipt.diagnostic == TrainingDiagnostic(
        "coupled_unit_renewal_count_v1", 0.0
    )
    assert empty.sleep_receipt.attempt_number == empty.progress.sleep_commits == 1
    assert pickle.dumps(runtime.candidate_snapshot().state) == original
    assert budget.updates_completed == 0

    arrive(runtime, clock, 1)
    assert len(shared.train_action("wake").training.updates) == 1
    before = runtime.candidate_snapshot().state
    assert before.unit_history.update_age.tolist() == [1, 1, 1]
    renewed = shared.train_action("sleep")
    assert renewed.sleep_receipt.diagnostic == TrainingDiagnostic(
        "coupled_unit_renewal_count_v1", 1.0
    )
    assert runtime.applied_consolidations == (empty.sleep_receipt, renewed.sleep_receipt)
    assert renewed.sleep_receipt.attempt_number == 2
    assert (
        renewed.progress.sleep_admissions
        == renewed.progress.sleep_native_attempts
        == renewed.progress.sleep_native_completions
        == renewed.progress.sleep_commits
        == 2
    )
    after = runtime.candidate_snapshot().state
    assert after.unit_history.unit_ids.tolist() == [3, 1, 2]
    assert after.unit_history.update_age.tolist() == [0, 1, 1]
    assert after.unit_history.next_unit_id == 4
    assert after.unit_history.updates == budget.updates_completed == 1
    np.testing.assert_array_equal(
        after.parameters.hidden_weights[-1][:, 1:], before.parameters.hidden_weights[-1][:, 1:]
    )
    assert after.parameters.output_weight[0, 0] == 0.0
    with pytest.raises(ValueError, match="envelope"):
        shared.train_action("sleep")

    arrive(runtime, clock, 3)
    assert len(shared.train_action("wake").training.updates) == 1
    final = runtime.candidate_snapshot()
    assert final.state.unit_history.update_age.tolist() == [1, 2, 2]
    assert final.state.unit_history.updates == final.wake_updates == budget.updates_completed == 2
    assert final.consolidation_attempts == final.consolidations_completed == 2
    assert gate.snapshot().admitted_updates == 4
    assert pickle.dumps(source.snapshot_state()) == original
    assert pickle.dumps(runtime.actor.snapshot_state().state) == original


def test_zero_replacements_spend_the_original_consolidation_quota():
    shared, runtime, _, _, budget, gate = wrapped(source=renewal_source(), max_consolidations=1)
    assert shared.train_action("sleep").sleep_receipt.diagnostic.value == 0
    with pytest.raises(ValueError, match="quota"):
        shared.train_action("sleep")
    progress = shared.adaptation_snapshot().progress
    assert progress.sleep_admissions == gate.snapshot().admitted_updates == 2
    assert progress.sleep_native_attempts == progress.sleep_commits == 1
    assert len(runtime.capture_consolidation_cursor().attempted_ids) == 1
    assert budget.updates_completed == 0


def test_lost_renewal_return_spends_the_attempt_and_stops_before_the_next_wake(monkeypatch):
    shared, runtime, clock, source, budget, gate = wrapped(source=renewal_source())
    original = pickle.dumps(source.snapshot_state())
    arrive(runtime, clock, 1)
    shared.train_action("wake")
    before = pickle.dumps(runtime.candidate_snapshot().state)
    renew = RenewableCoupledPredictiveCodingNetwork.renew_units

    def fail_after_reset(model, max_units):
        assert renew(model, max_units).indices == (0,)
        raise RuntimeError("lost renewal return")

    monkeypatch.setattr(RenewableCoupledPredictiveCodingNetwork, "renew_units", fail_after_reset)
    with pytest.raises(RuntimeError, match="lost renewal return"):
        shared.train_action("sleep")
    progress = shared.adaptation_snapshot().progress
    assert progress.sleep_admissions == progress.sleep_native_attempts == 1
    assert progress.sleep_native_completions == progress.sleep_commits == 0
    assert progress.sleep_publication_unknown and progress.unreturned_work_unknown
    cursor = runtime.capture_consolidation_cursor()
    assert len(cursor.attempted_ids) == 1 and cursor.consolidations == ()
    assert pickle.dumps(runtime.candidate_snapshot().state) == before
    for action in ("sleep", "wake"):
        with pytest.raises(ValueError, match="stopped"):
            shared.train_action(action)
    assert runtime.capture_consolidation_cursor() == cursor
    assert budget.updates_completed == 1 and gate.snapshot().admitted_updates == 2
    assert pickle.dumps(source.snapshot_state()) == original
    assert pickle.dumps(runtime.actor.snapshot_state().state) == original


def test_replaced_renewal_count_refuses_a_second_paid_action():
    shared, runtime, _, _, _, gate = wrapped(source=renewal_source())
    receipt = shared.train_action("sleep").sleep_receipt
    runtime._consolidations[0] = replace(receipt, diagnostic=replace(receipt.diagnostic, value=1.0))
    with pytest.raises(ValueError, match="evidence"):
        shared.train_action("sleep")
    assert gate.snapshot().admitted_updates == 1

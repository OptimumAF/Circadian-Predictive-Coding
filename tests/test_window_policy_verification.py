"""Literal classifier receipt controls. No model, stream, data source or trial."""

from copy import deepcopy
from dataclasses import asdict, replace
import json

import pytest

from src.app.window_policy_verification import WindowPolicyMismatch, verify_window_policy
from src.core.contextual_controller import ContextualChoice, ContextualEstimate, FittedController
from src.core.controller_objective import ControllerObjective
from src.core.reference_controller import ReferencePolicy


PERIOD_TWO = ReferencePolicy("periodic", period=2)


def _reader(events):
    count = len(events)
    return dict(
        events=events,
        fork_attempts=count,
        fork_completed=count,
        prediction_calls_attempted=count,
        prediction_calls_completed=count,
        prediction_rows_attempted=8 * count,
        prediction_rows_completed=8 * count,
        unreturned_prediction_unknown=False,
        unreturned_fork_unknown=False,
        pending_packets=0,
        peak_pending_rows=8 if count else 0,
    )


def _receipt(*, backlog=False):
    # Tick 1 waits. A correct wait consumes packet zero, otherwise tick 2
    # re-reads packet zero and leaves packet one pending.
    last = 0 if backlog else 1
    events = []
    decisions = []
    for tick, index, errors, action, reason in (
        (0, 0, 0, "wait", "no_ready_work_or_credit"),
        (1, 0, int(backlog), "wait", "periodic"),
        (2, last, 1, "wake1", "periodic"),
    ):
        feedback = None
        if tick:
            fields = dict(
                actor_version="a0",
                observed_at=index,
                arrived_at=index + 1,
                mistakes=errors,
                examples=8,
            )
            events.append(
                dict(
                    **fields,
                    batch_index=index,
                    candidate_version="c0",
                    wake_updates=0,
                    eligible=True,
                    reason="current_candidate",
                    scored_at=tick,
                    feedback_source="oldest_ready",
                )
            )
            feedback = dict(**fields, sample_id=f"batch-{index}", role="train")
        observation = dict(
            tick=tick,
            remaining_opportunities=3 - tick,
            ready_updates=tick - index,
            remaining_wake=2,
            actor_version="a0",
            feedback=feedback,
        )
        decisions.append(
            dict(
                observation=observation,
                choice=dict(action_id=action, reason=reason),
                returned=True,
                completed_updates=int(tick == 2),
            )
        )
    identity = dict(actor_version="a0", learner_version="c0", episode_id="attribution")
    applied = dict(
        **identity,
        observed_at=last,
        arrived_at=last + 1,
        applied_at=2,
        update_number=1,
        sample_id=f"batch-{last}",
        event_id=f"label-{last}",
        diagnostic=dict(definition="literal", value=1.0),
    )
    waits = (
        []
        if backlog
        else [
            dict(
                **identity,
                observed_at=0,
                arrived_at=1,
                acknowledged_at=1,
                wake_updates=0,
                candidate_revision=4,
                sample_id="batch-0",
                event_id="label-0",
            )
        ]
    )
    return dict(
        policy=asdict(PERIOD_TWO),
        status="complete",
        window_complete=True,
        decisions=decisions,
        next_tick=3,
        attempted_wakes=1,
        completed_updates=1,
        budget_updates=1,
        training_examples=8,
        replay_examples=0,
        score_forward_calls=0,
        unreturned_work_unknown=False,
        ready_feedback=dict(**_reader(events), feedback_mode="oldest_ready"),
        acknowledgement=dict(
            enabled=True,
            attempts=len(waits),
            returned=len(waits),
            unreturned_work_unknown=False,
            proof=_reader(deepcopy(events[: len(waits)])),
        ),
        applied_updates=[applied],
        acknowledged_experiences=waits,
        known_acknowledgements=deepcopy(waits),
        processed_packets=1 + len(waits),
        loop_processed_packets=1 + len(waits),
        pending_unapplied=int(backlog),
        applied_packet_indices=[last],
        consumption_complete=not backlog,
        training_complete=False,
        all_packets_fitted=False,
        unfitted_packets=1,
    )


def _verify(row, policy=PERIOD_TWO, delay=1, paid=1):
    return verify_window_policy(
        row,
        policy=policy,
        packets=2,
        label_delay=delay,
        rows_per_packet=8,
        wake_credit=2,
        budget_updates=paid,
    )


@pytest.mark.parametrize("backlog", [True, False])
def test_verified_wait_or_pending_oldest_packet(backlog):
    row = _receipt(backlog=backlog)
    saved = deepcopy(row)
    charges = _verify(row)
    assert charges.budget_updates == charges.attempted_wakes == 1
    assert charges.ready_rows_attempted == 16
    assert charges.proof_rows_attempted == (0 if backlog else 8)
    assert row == saved


@pytest.mark.parametrize("rewrite_header", [True, False])
def test_consistent_period_two_cannot_be_charged_as_period_one(rewrite_header):
    actual = _receipt()
    expected = replace(PERIOD_TWO, period=1)
    if rewrite_header:
        actual["policy"] = asdict(expected)
    with pytest.raises(WindowPolicyMismatch) as caught:
        _verify(actual, policy=expected)
    actual.clear()
    assert caught.value.charges.attempted_wakes == caught.value.charges.budget_updates == 1
    assert caught.value.charges.acknowledgement_attempts == 1
    assert caught.value.charges.ready_rows_attempted == 16


@pytest.mark.parametrize(
    "field",
    [
        "action",
        "reason",
        "observation",
        "feedback",
        "ready",
        "proof",
        "credit",
        "returned",
        "unpaid",
        "unknown",
        "late",
        "reordered",
        "delay",
        "budget",
        "attempt",
        "missing",
    ],
)
def test_reject_inconsistent_or_partial_receipts(field):
    row = _receipt()
    wait = row["decisions"][1]
    if field == "action":
        wait["choice"]["action_id"] = "skip"
    elif field == "reason":
        wait["choice"]["reason"] = "no_learning"
    elif field == "observation":
        wait["observation"]["actor_version"] = "stale"
    elif field == "feedback":
        wait["observation"]["feedback"]["arrived_at"] = 0
    elif field == "ready":
        row["ready_feedback"]["events"][0]["mistakes"] = 1
    elif field == "proof":
        row["acknowledgement"]["proof"]["events"][0]["scored_at"] = 2
    elif field == "credit":
        wait["observation"]["remaining_wake"] = 1
    elif field == "returned":
        wait["returned"] = 1
    elif field == "unpaid":
        row["budget_updates"] = True
    elif field == "unknown":
        row["unreturned_work_unknown"] = True
    elif field == "late":
        row["applied_updates"][0]["applied_at"] += 1
    elif field == "reordered":
        row["decisions"].reverse()
    elif field == "attempt":
        row["attempted_wakes"] = 2
    elif field == "missing":
        del row["ready_feedback"]
    with pytest.raises(WindowPolicyMismatch) as caught:
        _verify(row, delay=2 if field == "delay" else 1, paid=0 if field == "budget" else 1)
    charges = caught.value.charges
    assert charges.budget_updates == (0 if field == "budget" else 1)
    assert charges.attempted_wakes == (2 if field == "attempt" else 1)
    assert charges.ready_rows_attempted == (None if field == "missing" else 16)


def test_declared_fitted_table_and_binding_counts_survive_json():
    policy = FittedController(
        "a0",
        "literal-source",
        ControllerObjective(),
        4,
        (
            ContextualEstimate("clean", "wait", 1.0),
            ContextualEstimate("clean", "wake1", 0.0),
            ContextualEstimate("mistakes", "wait", 0.0),
            ContextualEstimate("mistakes", "wake1", 1.0),
        ),
        ContextualChoice("wait", "wake1"),
    )
    row = _receipt()
    row["policy"] = asdict(policy)
    row["controller_application"] = dict(
        binding_reads_attempted=9, binding_reads_completed=9, unreturned_binding_unknown=False
    )
    for decision, reason in zip(
        row["decisions"],
        ("no_arrived_context_ready_work_or_credit", "contextual_clean", "contextual_mistakes"),
        strict=True,
    ):
        decision["choice"]["reason"] = reason
    for report in (row, json.loads(json.dumps(row))):
        assert _verify(report, policy).binding_reads_attempted == 9
    with pytest.raises(WindowPolicyMismatch):
        _verify(row, replace(policy, state_digest="different"))
    row["controller_application"]["binding_reads_completed"] = 8
    with pytest.raises(WindowPolicyMismatch) as caught:
        _verify(row, policy)
    assert caught.value.charges.binding_reads_attempted == 9


def test_three_tick_delay_uses_physical_tick_for_periodic_decisions():
    row = _receipt()
    row["next_tick"] = 5
    idle, first, second = row["decisions"]
    row["decisions"] = [deepcopy(idle), deepcopy(idle), idle, first, second]
    for tick, decision in enumerate(row["decisions"]):
        observation = decision["observation"]
        observation.update(tick=tick, remaining_opportunities=5 - tick)
        if observation["feedback"]:
            observation["feedback"]["arrived_at"] += 2
    for reader in (row["ready_feedback"], row["acknowledgement"]["proof"]):
        for event in reader["events"]:
            event["arrived_at"] += 2
            event["scored_at"] += 2
    for key in ("acknowledged_experiences", "known_acknowledgements"):
        row[key][0].update(arrived_at=3, acknowledged_at=3)
    row["applied_updates"][0].update(arrived_at=4, applied_at=4)
    assert _verify(row, delay=3).budget_updates == 1
    row["known_acknowledgements"][0]["wake_updates"] = 1
    with pytest.raises(WindowPolicyMismatch):
        _verify(row, delay=3)


def test_failed_wake_with_missing_terminal_receipt_still_reports_attempts():
    row = _receipt()
    row.update(status="failed", attempted_wakes=2, unreturned_work_unknown=True)
    del row["applied_updates"]
    with pytest.raises(WindowPolicyMismatch) as caught:
        _verify(row)
    assert caught.value.charges.budget_updates == 1
    assert caught.value.charges.attempted_wakes == 2
    assert caught.value.charges.proof_rows_attempted == 8

"""Verify ordinary classifier-window metadata against an independent policy.

This is a read-only check of a detached application receipt. It does not run
the stream, grant evaluation access, recover hidden costs or score a policy.
"""

from dataclasses import asdict, dataclass
from typing import Any

from src.core.contextual_controller import FittedController, choose_contextual
from src.core.reference_controller import (
    ArrivedTrainingFeedback,
    ReferenceObservation,
    ReferencePolicy,
    choose_reference,
)

Row = dict[str, Any]


@dataclass(frozen=True)
class WindowCharges:
    """Reported attempts remain claims on rejection. Only budget_updates is external."""

    budget_updates: int | None
    attempted_wakes: int | None
    acknowledgement_attempts: int | None
    ready_rows_attempted: int | None
    proof_rows_attempted: int | None
    binding_reads_attempted: int | None


class WindowPolicyMismatch(ValueError):
    def __init__(self, charges: WindowCharges):
        super().__init__("window does not verify against the declared policy and paid work")
        self.charges = charges


def _count(value):
    return value if type(value) is int and 0 <= value < 2**63 else None


def _mapping(value):
    return value if type(value) is dict else {}


def _charges(report, budget_updates):
    row = _mapping(report)
    ack = _mapping(row.get("acknowledgement"))
    application = _mapping(row.get("controller_application"))
    return WindowCharges(
        _count(budget_updates),
        _count(row.get("attempted_wakes")),
        _count(ack.get("attempts")),
        _count(_mapping(row.get("ready_feedback")).get("prediction_rows_attempted")),
        _count(_mapping(ack.get("proof")).get("prediction_rows_attempted")),
        _count(application.get("binding_reads_attempted")),
    )


def _require(condition):
    if not condition:
        raise ValueError("window mismatch")


def _same(actual, expected):
    # JSON represents the fitted table tuple as a list. Keep scalar types strict.
    if type(expected) is tuple and type(actual) is list:
        expected = list(expected)
    _require(type(actual) is type(expected))
    if type(expected) is dict:
        _require(actual.keys() == expected.keys())
        _fields(actual, **expected)
    elif type(expected) in (tuple, list):
        _require(len(actual) == len(expected))
        for value, wanted in zip(actual, expected, strict=True):
            _same(value, wanted)
    else:
        _require(actual == expected)


def _fields(row, **fields):
    _require(type(row) is dict)
    for key, expected in fields.items():
        _same(row[key], expected)


def _rows(items, count):
    _require(type(items) is list and len(items) == count)
    return items


def _events(reader, count, rows):
    _fields(
        reader,
        fork_attempts=count,
        fork_completed=count,
        prediction_calls_attempted=count,
        prediction_calls_completed=count,
        prediction_rows_attempted=count * rows,
        prediction_rows_completed=count * rows,
        pending_packets=0,
        peak_pending_rows=rows if count else 0,
        unreturned_prediction_unknown=False,
        unreturned_fork_unknown=False,
    )
    return _rows(reader["events"], count)


def _verify(report, policy, packets, delay, rows, credit, paid):
    _require(type(policy) in (ReferencePolicy, FittedController))
    policy.__post_init__()
    _require(type(packets) is int and 1 <= packets <= 31)
    _require(type(delay) is int and 0 <= delay <= 512)
    _require(type(rows) is int and 1 <= rows <= 4096 // packets)
    _require(type(credit) is int and 0 <= credit <= packets)
    _require(type(paid) is int and 0 <= paid <= credit)
    ticks = packets + delay
    _require(
        type(report) is dict and "prequential" not in report and "arrived_observation" not in report
    )
    _fields(
        report,
        policy=asdict(policy),
        status="complete",
        window_complete=True,
        next_tick=ticks,
        attempted_wakes=paid,
        completed_updates=paid,
        budget_updates=paid,
        training_examples=paid * rows,
        replay_examples=0,
        score_forward_calls=0,
        unreturned_work_unknown=False,
    )
    if type(policy) is FittedController:
        # Initial binding, both boundaries of every tick and each ready read.
        bindings = 1 + 2 * ticks + packets
        _fields(
            report["controller_application"],
            binding_reads_attempted=bindings,
            binding_reads_completed=bindings,
            unreturned_binding_unknown=False,
        )
        _require(policy.learner_version == "a0")
    else:
        _require("controller_application" not in report)

    decisions = _rows(report["decisions"], ticks)
    applied = _rows(report["applied_updates"], paid)
    acknowledged = report["acknowledged_experiences"]
    _require(type(acknowledged) is list and len(acknowledged) <= packets - paid)
    known = _rows(report["known_acknowledgements"], len(acknowledged))
    ack = report["acknowledgement"]
    _fields(
        ack,
        enabled=True,
        attempts=len(acknowledged),
        returned=len(acknowledged),
        unreturned_work_unknown=False,
    )
    _fields(report["ready_feedback"], feedback_mode="oldest_ready")
    ready = _events(report["ready_feedback"], packets, rows)
    proofs = _events(ack["proof"], len(acknowledged), rows)
    wakes = waits = 0
    indices = []
    for tick, decision in enumerate(decisions):
        processed = wakes + waits
        arrived = max(0, tick - delay + 1)
        feedback = None
        if arrived:
            event = ready[tick - delay]
            mistakes = _count(event["mistakes"])
            _require(mistakes is not None)
            _same(
                event,
                dict(
                    mistakes=mistakes,
                    batch_index=processed,
                    observed_at=processed,
                    arrived_at=processed + delay,
                    scored_at=tick,
                    actor_version="a0",
                    candidate_version="c0",
                    wake_updates=wakes,
                    eligible=True,
                    reason="current_candidate",
                    feedback_source="oldest_ready",
                    examples=rows,
                ),
            )
            feedback = ArrivedTrainingFeedback(
                "train",
                f"batch-{processed}",
                "a0",
                processed,
                processed + delay,
                event["mistakes"],
                rows,
            )
        observation = ReferenceObservation(
            tick, ticks - tick, arrived - processed, credit - wakes, "a0", feedback
        )
        choice = (
            choose_reference(policy, observation)
            if type(policy) is ReferencePolicy
            else choose_contextual(policy, observation)
        )
        _fields(decision, returned=True, observation=asdict(observation), choice=asdict(choice))
        identity = dict(
            sample_id=f"batch-{processed}",
            episode_id="attribution",
            event_id=f"label-{processed}",
            actor_version="a0",
            learner_version="c0",
            observed_at=processed,
            arrived_at=processed + delay,
        )
        if choice.action_id == "wake1":
            _fields(applied[wakes], **identity, applied_at=tick, update_number=wakes + 1)
            wakes += 1
            indices.append(processed)
        elif feedback is not None and feedback.mistakes == 0:
            _same(proofs[waits], event)
            # Each recorded experience, arrived label and consumption advances
            # the pristine actor-shadow revision once in this TRAIN-only mode.
            revision = min(packets, tick + 1) + arrived + processed + 1
            expected = dict(
                **identity, acknowledged_at=tick, wake_updates=wakes, candidate_revision=revision
            )
            _same(acknowledged[waits], expected)
            _same(known[waits], expected)
            waits += 1
        _fields(decision, completed_updates=wakes)
    _require(wakes == paid and waits == len(acknowledged))
    _fields(
        report,
        processed_packets=wakes + waits,
        loop_processed_packets=wakes + waits,
        pending_unapplied=packets - wakes - waits,
        applied_packet_indices=indices,
        consumption_complete=wakes + waits == packets,
        training_complete=wakes == packets,
        all_packets_fitted=wakes == packets,
        unfitted_packets=packets - wakes,
    )


def verify_window_policy(
    report: Row,
    *,
    policy: ReferencePolicy | FittedController,
    packets: int,
    label_delay: int,
    rows_per_packet: int,
    wake_credit: int,
    budget_updates: int,
) -> WindowCharges:
    """Check one complete a0/c0 TRAIN window with oldest-ready feedback and verified waits.

    Supply the original policy, schedule and external paid counter independently.
    A mismatch raises WindowPolicyMismatch with detached available cost counters.
    Neither outcome consumes the receipt or authorizes another window.
    """
    charges = _charges(report, budget_updates)
    try:
        _verify(report, policy, packets, label_delay, rows_per_packet, wake_credit, budget_updates)
    except (ValueError, TypeError, AttributeError, IndexError, KeyError, OverflowError):
        raise WindowPolicyMismatch(charges) from None
    return charges

"""Reconcile one trusted feedback report against an already checked writer ledger."""

from scripts.feedback_packet_cycle import CycleWork
from scripts.feedback_packet_writer import _CANDIDATE, _SOURCE
from scripts.long_feedback_schedule import SCHEDULE
from src.adapters.native_wake_publication import POLICY
from src.core.checkpoint_codec import require_codec_digest
from src.core.promotion_guard import (
    PromotionDecision,
    PromotionEvidence,
    PromotionGuardReport,
    PromotionPolicy,
    decide_promotion,
    require_sample_keys,
)


def _require_decision(report: PromotionGuardReport) -> None:
    policy = report.policy
    if type(policy) is not PromotionPolicy or policy != POLICY:
        raise ValueError("unexpected feedback assessment policy")
    # Policy construction accepts int thresholds. Python equality alone
    # would admit an integer zero in place of a declared float.
    if any(
        type(value) is not float
        for value in (
            policy.min_new_utility,
            policy.min_new_gain,
            policy.max_old_drop,
            policy.max_prediction_seconds,
        )
    ):
        raise ValueError("unexpected feedback policy threshold type")
    evidence = report.evidence
    if type(evidence) is not PromotionEvidence:
        raise ValueError("expected measured feedback evidence")
    # A completed slot had four valid two-row returns. A utility below the
    # policy threshold still counts, but an absent measurement cannot.
    seconds = evidence.candidate_max_prediction_seconds
    size = evidence.candidate_resource_bytes
    if (
        any(type(value) is not float or not 0 <= value <= 1 for value in evidence.utilities)
        or type(seconds) is not float
        or not (seconds >= 0)
        or type(size) is not int
        or size <= 0
    ):
        raise ValueError("incomplete feedback measurements")
    decision = report.decision
    if (
        type(decision) is not PromotionDecision
        or type(decision.accepted) is not bool
        or decision != decide_promotion(POLICY, evidence)
    ):
        raise ValueError("feedback verdict or reasons disagree with the evidence")


def require_report(
    report: PromotionGuardReport, *, number: int, work: CycleWork, actor_digest: str
) -> None:
    """Use the applied tick including deferral. The live callback bound candidate bytes."""
    if (
        type(report) is not PromotionGuardReport
        or type(number) is not int
        or not 1 <= number <= len(SCHEDULE.packets)
        or number > len(work.applied)
        or not SCHEDULE.packets[number - 1].guard_due
    ):
        raise ValueError("expected a report at a committed guard boundary")
    require_codec_digest(actor_digest)
    require_codec_digest(report.actor_snapshot_digest)
    require_codec_digest(report.candidate_snapshot_digest)
    revision = report.candidate_revision
    if (
        report.actor_snapshot_digest != actor_digest
        or report.actor_version != _SOURCE
        or report.learner_version != _CANDIDATE
        or type(revision) is not tuple
        or any(type(value) is not int for value in revision)
        or revision != (number, 0, 0)
    ):
        raise ValueError("feedback snapshot, model version or revision differs")

    tick = work.applied[number - 1].applied_at
    arrivals = report.label_arrivals
    if (
        type(report.assessed_at) is not int
        or report.assessed_at != tick
        or type(arrivals) is not tuple
        or any(type(value) is not int for value in arrivals)
        or arrivals != (tick, tick)
    ):
        raise ValueError("feedback assessment must follow the matching commitment")

    # Match the literal keys of scheduled_feedback_window._guard without rebuilding arrays.
    require_sample_keys(report.training_ids)
    require_sample_keys(report.new_guard_keys)
    require_sample_keys(report.old_guard_keys)
    expected = tuple(sorted((row.episode_id, row.sample_id) for row in work.applied[:number]))
    if (
        report.training_ids != expected
        or report.new_guard_task_id != "new"
        or report.old_guard_task_id != "old"
        or report.new_guard_keys != (("new", "minus"), ("new", "plus"))
        or report.old_guard_keys != (("old", "minus"), ("old", "plus"))
    ):
        raise ValueError("feedback TRAIN prefix or inner guard identities differ")
    _require_decision(report)

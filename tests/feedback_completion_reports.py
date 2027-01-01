"""Change one report field in detached evidence from the shared scripted completion."""

from dataclasses import replace

import pytest

from scripts.feedback_completion import checked_completion


def _reject_copy(completed, index, replacement):
    inputs = dict(completed.inputs)
    reports = inputs["reports"]
    original = reports[index]
    assert replacement is not original
    inputs["reports"] = reports[:index] + (replacement,) + reports[index + 1 :]

    with pytest.raises(ValueError):
        checked_completion(**inputs)

    assert completed.assessment.reports[index] is original
    assert completed.assessment.attempted == completed.assessment.returned == 256


@pytest.mark.parametrize(
    "field",
    [
        "actor_version",
        "learner_version",
        "candidate_revision",
        "actor_snapshot_digest",
        "candidate_snapshot_digest",
        "training_ids",
        "new_guard_task_id",
        "old_guard_keys",
        "label_arrivals",
        "assessed_at",
        "policy",
    ],
)
def test_completion_binds_the_intermediate_report_to_its_prefix(completed, field):
    # Packet 256 is interior: checking the first and final reports would miss this edit.
    index = 31
    report = completed.inputs["reports"][index]
    assert report.candidate_revision == (256, 0, 0)
    changed = {
        "actor_version": "stale-base",
        "learner_version": "foreign-learner",
        # False compares equal to zero but is not a revision counter.
        "candidate_revision": (256, False, 0),
        "actor_snapshot_digest": report.candidate_snapshot_digest,
        "candidate_snapshot_digest": "G" * 64,
        "training_ids": report.training_ids[::-1],
        "new_guard_task_id": report.old_guard_task_id,
        "old_guard_keys": report.old_guard_keys[::-1],
        "label_arrivals": (report.assessed_at, report.assessed_at - 1),
        "assessed_at": report.assessed_at + 1,
        # A looser limit would preserve a pass on the same observations.
        "policy": replace(report.policy, max_resource_bytes=report.policy.max_resource_bytes + 1),
    }
    damaged = replace(report, **{field: changed[field]})
    if field == "candidate_revision":
        assert damaged == report and damaged.candidate_revision[1] is False
    else:
        assert damaged != report
    _reject_copy(completed, index, damaged)


@pytest.mark.parametrize("fault", ["old-task-loss", "extra-reason"])
def test_completion_recomputes_the_entire_final_decision(completed, fault):
    report = completed.inputs["reports"][63]
    assert report.decision.accepted is True and report.decision.reasons == ()
    if fault == "old-task-loss":
        # The callback and report still agree, but the evidence requires refusal.
        assert report.evidence.actor_old_utility == 1.0
        damaged = replace(report, evidence=replace(report.evidence, candidate_old_utility=0.0))
    else:
        # Agreement on the boolean alone cannot justify an invented reason.
        conflict = replace(report.decision, reasons=("old_task_retention",))
        damaged = replace(report, decision=conflict)
    _reject_copy(completed, 63, damaged)

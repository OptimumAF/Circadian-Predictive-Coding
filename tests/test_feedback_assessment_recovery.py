"""One invented 16-update prefix with delayed service and scripted binary readouts."""

from contextlib import ExitStack

import numpy as np
from feedback_assessment_fixtures import make_assessed
from guarded_cycle_fixtures import ORIGIN

from scripts.feedback_guard_meter import GuardWork
from scripts.feedback_train_blocks import RestorationWork
from src.adapters.promotion_rejection_demo import _digest, _serialized
from src.adapters.native_wake_publication import POLICY
from src.core.actor_ports import VersionedState
from src.core.promotion_guard import PromotionDecision

_MS = 1_000_000


def test_old_task_refusal_at_deferred_eight_can_recover_at_sixteen_without_publishing(monkeypatch):
    scenario = make_assessed(monkeypatch)
    lane, assessment = scenario.lane, scenario.assessment
    arrive, wait = lane.arrive, lane.wait
    candidate = scenario.candidate
    revisions: list[int] = []
    probes: list[tuple[int, str]] = []
    due = ORIGIN + 4380 * _MS  # Packet 8 has observation tick 168 and label tick 172.
    initial = assessment.reports

    with ExitStack() as reader:

        def arrival(number):
            label = arrive(number)
            if number == 8:
                assert lane.now == due
                reader.enter_context(lane.gate.serving())
                lane.now += 7 * _MS
            return label

        def release(target):
            if lane.gate.snapshot().active_serving_requests:
                pending = lane.cycle.work
                assert target == due + 107 * _MS
                assert pending.timings[7].first_deferred_reason == "serving_active"
                assert pending.admitted == pending.completed == len(pending.applied) == 7
                assert pending.restoration == RestorationWork(7, 56, 1344, 7, 7)
                assert lane.cycle.guards == GuardWork() and assessment.reports == ()
                reader.close()
            return wait(target)

        def snapshot(number):
            assert number == 8 * (len(revisions) + 1)
            assert lane.budget.updates_completed == len(lane.cycle.work.applied) == number
            assert lane.cycle.work.applied[-1].applied_at == (176 if number == 8 else 362)
            assert lane.cycle.guards.recommendation is None
            if number == 16:
                assert lane.cycle.guards.verdicts == (False,)
                assert assessment.reports[0].decision.reasons == ("old_task_retention",)
            revisions.append(number)
            return candidate(number)

        def predict(step, x):
            assert assessment.attempted == len(probes) + 1 <= 8
            assert assessment.returned == len(probes)
            assert not lane.gate.snapshot().training_active
            assert x.shape == (2, 2) and x.dtype == np.float64
            task = "new" if x[0, 0] == 0 else "old"
            axis = 1 if task == "new" else 0
            assert x[:, axis].tolist() == [-0.73, 0.73] and (x[:, 1 - axis] == 0).all()
            probes.append((step, task))
            lane.now += 2 * _MS
            # Only the first candidate forgets the old pair. Both new-task rows stay correct.
            if step == 8 and task == "old":
                return np.array([[1.0], [0.0]])
            return np.array([[0.0], [1.0]])

        lane.arrive, lane.wait = arrival, release
        scenario.candidate, scenario.predict = snapshot, predict
        scenario.run_prefix(16)

    assert initial == () and revisions == [8, 16]
    assert probes == [(step, task) for n in (8, 16) for task in ("new", "old") for step in (0, n)]
    assert assessment.attempted == assessment.returned == 8
    work = lane.cycle.work
    assert work.terminal and work.deferrals == 1 and work.completed == work.admitted == 16
    assert lane.gate.snapshot().deferrals == (("serving_active", 1),)
    assert work.restoration == RestorationWork(16, 128, 3072, 16, 16)
    eighth = work.timings[7]
    assert eighth.first_poll_return_ns == due + 7 * _MS
    assert eighth.deferred_wake_ns == eighth.second_poll_return_ns == due + 107 * _MS
    assert eighth.second_deferred_reason is None
    for number, row in enumerate(work.applied, 1):
        observed = 24 * (number - 1)
        label = observed + (2, 4, 6)[(number - 1) % 3]
        assert row.update_number == number
        assert (row.episode_id, row.sample_id, row.event_id) == (
            "pilot",
            f"packet-{number}",
            f"label-{number}",
        )
        assert (row.actor_version, row.learner_version) == ("pilot-base", "pilot-new")
        assert (row.observed_at, row.arrived_at) == (observed, label)
        assert row.applied_at == (176 if number == 8 else label)

    assert type(assessment.reports) is tuple and len(assessment.reports) == 2
    for number, tick, report in zip((8, 16), (176, 362), assessment.reports, strict=True):
        assert report.policy == POLICY
        assert (report.actor_version, report.learner_version) == ("pilot-base", "pilot-new")
        assert report.candidate_revision == (number, 0, 0)
        assert report.actor_snapshot_digest == _digest({"step": 0})
        assert report.candidate_snapshot_digest == _digest({"step": number})
        assert report.label_arrivals == (tick, tick) and report.assessed_at == tick
        keys = tuple(("pilot", f"packet-{i}") for i in range(1, number + 1))
        assert report.training_ids == tuple(sorted(keys))
        assert report.new_guard_task_id == "new" and report.old_guard_task_id == "old"
        assert report.new_guard_keys == (("new", "minus"), ("new", "plus"))
        assert report.old_guard_keys == (("old", "minus"), ("old", "plus"))
        assert set(keys).isdisjoint(report.new_guard_keys + report.old_guard_keys)
        evidence = report.evidence
        assert evidence.utilities == (1.0, 1.0, 1.0, 0.0 if number == 8 else 1.0)
        assert evidence.numerically_valid and evidence.actions_safe
        assert evidence.candidate_resource_bytes == len(_serialized({"step": number}))
        elapsed = evidence.candidate_max_prediction_seconds
        assert elapsed is not None and abs(elapsed - 0.002) < 1e-12

    refused, recovered = assessment.reports
    assert refused.decision == PromotionDecision(False, ("old_task_retention",))
    assert recovered.decision == PromotionDecision(True, ())
    # The second check can pass while the writer is still far from packet 512.
    stamps = (due + 115 * _MS, ORIGIN + 9138 * _MS)
    assert lane.cycle.guards == GuardWork(2, 2, (False, True), stamps, None)
    assert lane.cycle.guards.recommendation is None
    assert scenario.actor == VersionedState("pilot-base", {"step": 0})

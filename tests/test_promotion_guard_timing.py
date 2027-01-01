"""Promotion evaluation boundaries with scalar ports and scripted clocks only."""

from unittest.mock import Mock, call

import pytest

from src.app import promotion_guard_evaluation as guard
from src.core.actor_ports import CandidateState, VersionedState
from src.core.experience import ExperienceRole
from src.core.promotion_guard import GuardBatch, PromotionPolicy


def evaluate(monkeypatch, wall, *, limit=1, denied=None, fault=None, **options):
    monkeypatch.setattr(guard, "perf_counter_ns", wall)
    probes = Mock() if denied is None else denied
    previous_ticks = wall.call_count
    probes.attach_mock(wall, "outer")
    probes.policy_time.side_effect = [fault] if fault else range(8)
    probes.digest.side_effect = lambda state: str(state) * 64

    def predictor(state):
        port = Mock()
        port.predict.side_effect = lambda features: probes.predict(state, features)
        port.restore_state.side_effect = probes.restore
        port.snapshot_state.side_effect = lambda: probes.snapshot(state)
        port.train_batch.side_effect = AssertionError("unexpected training")
        return port

    probes.snapshot.side_effect = lambda state: state
    probes.build.side_effect = predictor
    probes.predict.side_effect = lambda state, features: state
    probes.score.side_effect = lambda prediction, target: prediction
    evaluator = guard.PromotionGuardEvaluator(
        build_learner=probes.build,
        utility=probes.score,
        actions=lambda prediction: ("ok",),
        state_valid=lambda state: True,
        prediction_valid=lambda prediction: True,
        resource_bytes=lambda state: 1,
        state_digest=probes.digest,
        clock=probes.policy_time,
        **options,
    )
    if not options:
        assert vars(evaluator).keys() == set(
            "_build _utility _actions _state_valid _prediction_valid _resource _digest _clock".split()
        )
    payload = "new" if denied is None else Sealed()
    role: ExperienceRole = "inner_guard" if denied is None else "train"
    report = evaluator.evaluate(
        PromotionPolicy("gain", "size", 1, 1, 0, limit, 1, ("ok",)),
        VersionedState("base", 0),
        CandidateState("base", "next", 1, 1, 0, 0),
        GuardBatch("new", (("n", "1"),), 1, payload, 1, "inner_guard"),
        GuardBatch("old", (("o", "1"),), 1, "old", 1, role),
        now=1,
        training_ids=frozenset(),
    )
    assert probes.build.call_args_list == [call(0), call(1)]
    assert probes.restore.call_args_list == [call(0), call(1)]
    assert probes.predict.call_args_list == [
        call(0, "new"),
        call(1, "new"),
        call(0, "old"),
        call(1, "old"),
    ]
    assert probes.snapshot.call_args_list == [call(0), call(1)]
    if wall.call_count != previous_ticks:
        assert probes.mock_calls[0] == probes.mock_calls[-1] == call.outer()
    assert probes.policy_time.call_count == 8
    assert probes.score.call_count == 4
    assert report.evidence.candidate_max_prediction_seconds == 1
    return report


def test_default_does_not_read_outer_clock(monkeypatch):
    wall = Mock(side_effect=AssertionError("timing disabled"))
    report = evaluate(monkeypatch, wall)
    wall.assert_not_called()
    assert report.decision.accepted


def test_inclusive_interval_is_separate_from_decision_and_consumed_once(monkeypatch):
    observation = guard.GuardEvaluationObservation()
    assert (observation.outcome, observation.elapsed_ns) == ("absent", None)
    wall = Mock(side_effect=[10, 4_000_000_010])
    first = evaluate(monkeypatch, wall, observation=observation)
    assert first.decision.accepted
    assert (observation.outcome, observation.elapsed_ns) == ("returned", 4_000_000_000)
    second = evaluate(monkeypatch, wall, observation=observation)
    assert second == first
    assert wall.call_count == 2
    assert (observation.outcome, observation.elapsed_ns) == ("returned", 4_000_000_000)


def test_zero_interval_does_not_clear_policy_latency_refusal(monkeypatch):
    observation = guard.GuardEvaluationObservation()
    wall = Mock(side_effect=[6, 6])
    report = evaluate(monkeypatch, wall, observation=observation, limit=0)
    assert report.decision.reasons == ("latency",)
    assert (observation.outcome, observation.elapsed_ns) == ("returned", 0)
    assert wall.call_count == 2


@pytest.mark.parametrize(
    "ticks",
    [(OSError(), 5), (5, OSError()), (True, 2), (-1, 4), (4, 3), (0, 2**63)],
)
def test_unavailable_outer_time_preserves_decision(monkeypatch, ticks):
    observation = guard.GuardEvaluationObservation()
    wall = Mock(side_effect=ticks)
    report = evaluate(monkeypatch, wall, observation=observation)
    assert report.decision.accepted
    assert (observation.outcome, observation.elapsed_ns) == ("returned", None)
    assert wall.call_count == 2


class Sealed:
    def __deepcopy__(self, memo):
        raise AssertionError("new payload copied before old role was checked")


def test_refusal_is_observed_before_payload_access(monkeypatch):
    probes = Mock()
    observation = guard.GuardEvaluationObservation()
    wall = Mock(side_effect=[10, 17])
    with pytest.raises(ValueError, match="inner_guard"):
        evaluate(monkeypatch, wall, observation=observation, denied=probes)
    assert probes.mock_calls == [call.outer(), call.outer()]
    assert (observation.outcome, observation.elapsed_ns) == ("raised", 7)


def test_policy_clock_failure_survives_outer_clock_failure(monkeypatch):
    observation = guard.GuardEvaluationObservation()
    wall = Mock(side_effect=[12, OSError()])
    fault = RuntimeError("policy clock")
    with pytest.raises(RuntimeError) as failure:
        evaluate(monkeypatch, wall, observation=observation, fault=fault)
    assert failure.value is fault
    assert (observation.outcome, observation.elapsed_ns) == ("raised", None)
    assert wall.call_count == 2

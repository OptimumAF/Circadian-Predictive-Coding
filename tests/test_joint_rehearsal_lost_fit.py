"""Paid joint TRAIN failures at the scripted fit boundary, without native work."""

from dataclasses import replace

import pytest

from scripts.two_cue_bank import _arrival
from src.adapters.minigrid_learning_pilot import _batch
from src.adapters.minigrid_recurrent_readout import RecurrentReadoutLearner, RecurrentReadoutPolicy
from src.app.context_joint_rehearsal import RecurrentJointReplayPolicy
from src.app.coupled_attribution import AttributionStream, _same_value
from src.app.stream_rehearsal import RecentStreamReplayPolicy, StreamRehearsal
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.circadian_predictive_coding import ReplayRetentionBudget
from src.core.demonstration_episode import EpisodeReplaySchema
from src.core.learner_ports import TrainingUpdateFailed
from test_recurrent_readout import scripted as scripted


@pytest.mark.parametrize("fault", ["lost_return", "replaced_receipt"])
def test_paid_joint_fit_failure_keeps_previous_commit_and_all_exposures(scripted, fault):
    source = RecurrentReadoutLearner(RecurrentReadoutPolicy(joint_episodes=True))
    initial = source.snapshot_state()
    packets = tuple(_batch(_arrival(i, context, "blue")) for i, context in enumerate("ABC", 1))
    wake = ToyBudgetSession(ToyExecutionBudget(max_training_updates=3), lambda: 0.0)
    replay = ToyBudgetSession(ToyExecutionBudget(max_replay_examples=45), lambda: 0.0)
    schema = EpisodeReplaySchema(148, 9, 7)
    bank = StreamRehearsal(
        source,
        wake,
        RecentStreamReplayPolicy(
            1, 27, ReplayRetentionBudget(27, 3 * 8 * (schema.encoded_dim + 1))
        ),
        replay_budget=replay,
        total_updates=3,
        input_dim=148,
        episode_schema=schema,
        joint_recurrent=RecurrentJointReplayPolicy(),
    )
    stream = AttributionStream(
        source,
        packets,
        (),
        checkpoint_updates=(0, 3),
        label_delay=2,
        budget=wake,
        rehearsal=bank,
        training_only=True,
        replay_consent=True,
    )
    runtime = stream._runtime
    actor = runtime.actor.snapshot_state()
    paid_at_entry = []

    def interrupt(hidden, targets, classes):
        paid_at_entry.append(replay.replay_examples_completed)
        result = scripted.fit_port(hidden, targets, classes)
        if len(hidden) == 27:
            if fault == "lost_return":
                raise RuntimeError("lost joint fit reply")
            # Substitute an equal value while the fork owns the unpublished fit.
            applied = runtime._inbox._applied
            receipt = next(item for item in applied.values() if item.update_number == 3)
            applied[receipt.episode_id, receipt.sample_id] = replace(receipt)
        return result

    scripted.fit_override = interrupt
    if fault == "lost_return":
        with pytest.raises(TrainingUpdateFailed) as failure:
            stream.run_until(3)
        assert isinstance(failure.value.__cause__, RuntimeError)
        assert str(failure.value.__cause__) == "lost joint fit reply"
    else:
        with pytest.raises(ValueError, match="original arrived, consented TRAIN receipt"):
            stream.run_until(3)

    assert paid_at_entry == [0, 0, 18, 18, 45]
    report = bank.report
    skipped, paid, refused = report["events"]
    assert [skipped["status"], paid["status"], refused["status"]] == [
        "skipped",
        "complete",
        "failed",
    ]
    assert [row["charged_exposures"] for row in report["events"]] == [0, 18, 27]
    assert (
        report["stopped"] and replay.replay_examples_completed == report["charged_exposures"] == 45
    )
    assert refused["attempted_updates"] == 1 and refused["committed_updates"] == 0
    assert refused["receipt"] is None
    assert (
        refused["returned_updates"]
        == len(refused["diagnostics"])
        == int(fault == "replaced_receipt")
    )
    if fault == "lost_return":
        work = refused["native_failure_work"]["work"]
        assert work == failure.value.work
        assert work["feature_calls_attempted"] == work["feature_calls_returned"] == 3
        assert work["feature_rows_attempted"] == work["feature_rows_returned"] == 27
        assert work["fit_calls_attempted"] == 1 and work["fit_calls_returned"] == 0
        assert work["fit_rows_attempted"] == 27 and work["fit_rows_returned"] == 0
        assert (work["committed_updates"], work["committed_rows"]) == (4, 45)
        assert work["failure_work_may_be_unobserved"] is True

    assert [receipt.arrived_at for receipt in runtime.applied_updates] == [2, 3, 4]
    assert [receipt.event_id for receipt in runtime.applied_consolidations] == [paid["event_id"]]
    candidate = runtime.candidate_snapshot()
    assert (
        candidate.wake_updates,
        candidate.consolidation_attempts,
        candidate.consolidations_completed,
    ) == (3, 2, 1)
    assert (candidate.state.completed_updates, candidate.state.training_examples) == (4, 45)
    assert candidate.state.failure is None
    assert _same_value(source.snapshot_state(), initial)
    assert _same_value(runtime.actor.snapshot_state(), actor)
    with pytest.raises(ValueError, match="failed or finished"):
        stream.run_until(3)
    assert _same_value(bank.report, report)
    assert replay.replay_examples_completed == 45 and wake.updates_completed == 3
    assert [len(raw) for _, raw in scripted.features] == [9] * 8
    assert [len(hidden) for hidden, _, _ in scripted.fits] == [9, 9, 18, 9, 27]
    assert not scripted.predictions

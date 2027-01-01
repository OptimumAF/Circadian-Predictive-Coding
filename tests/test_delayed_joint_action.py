"""A future TRAIN action must not influence either cue before its release."""

from copy import deepcopy
from dataclasses import replace

import numpy as np

from scripts.two_cue_bank import _arrival
from src.adapters.minigrid_learning_pilot import _batch
from src.adapters.minigrid_recurrent_readout import RecurrentReadoutLearner, RecurrentReadoutPolicy
from src.app.context_joint_rehearsal import RecurrentJointReplayPolicy
from src.app.coupled_attribution import AttributionStream, _same_value
from src.app.stream_rehearsal import RecentStreamReplayPolicy, StreamRehearsal
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.circadian_predictive_coding import ReplayRetentionBudget
from src.core.demonstration_episode import EpisodeReplaySchema
from test_recurrent_readout import scripted as scripted


def _arm(source, packets, scripted):
    initial = source.snapshot_state()
    fit_start, raw_start = len(scripted.fits), len(scripted.features)
    seen = []

    def observe(observation, candidate):
        seen.append((observation, candidate.wake_updates, candidate.state))

    wake = ToyBudgetSession(ToyExecutionBudget(max_training_updates=4), lambda: 0.0)
    replay = ToyBudgetSession(ToyExecutionBudget(max_replay_examples=36), lambda: 0.0)
    schema = EpisodeReplaySchema(148, 9, 7)
    bank = StreamRehearsal(
        source,
        wake,
        RecentStreamReplayPolicy(
            1, 18, ReplayRetentionBudget(36, 4 * 8 * (schema.encoded_dim + 1))
        ),
        replay_budget=replay,
        total_updates=4,
        input_dim=148,
        episode_schema=schema,
        joint_recurrent=RecurrentJointReplayPolicy(),
    )
    stream = AttributionStream(
        source,
        packets,
        (),
        checkpoint_updates=(0, 3, 4),
        label_delay=2,
        budget=wake,
        rehearsal=bank,
        training_only=True,
        replay_consent=True,
        observe_features=observe,
    )
    actor = stream._runtime.actor.snapshot_state()
    # Tick 3 exposes the final red features. Tick 4 fits and replays blue.
    stream.run_until(3)
    assert [(obs.tick, count) for obs, count, _ in seen] == [(0, 0), (1, 0), (2, 0), (3, 1)]
    assert _same_value(seen[-1][0].features, packets[-1].features)
    assert len(scripted.fits) - fit_start == 4 and len(scripted.features) - raw_start == 5
    assert replay.replay_examples_completed == 18 and bank.retention.example_count == 27
    events = bank.report["events"]
    assert [row["status"] for row in events] == ["skipped", "skipped", "complete", "not_run"]
    assert events[2]["joint_recurrent"]["retained_episode_ids"] == ["1-blue"]
    prefix = (seen, stream.candidate_snapshot(), bank.retention, scripted.fits[fit_start:])

    # Only tick 5 releases the changed action. Its joint fit must reuse A-red.
    stream.run_until(4)
    candidate = stream.candidate_snapshot()
    report = stream.finish()
    events = report["rehearsal"]["events"]
    assert [row["arrived_at"] for row in report["applied_updates"]] == [2, 3, 4, 5]
    assert [row["charged_exposures"] for row in events] == [0, 0, 18, 18]
    assert events[3]["status"] == "complete"
    assert events[3]["joint_recurrent"]["retained_episode_ids"] == ["2-red"]
    assert report["training_examples"] == replay.replay_examples_completed == 36
    assert (candidate.completed_updates, candidate.training_examples) == (6, 72)
    assert report["score_forward_calls"] == 0 and not scripted.predictions
    assert _same_value(source.snapshot_state(), initial)
    assert _same_value(stream._runtime.actor.snapshot_state(), actor)
    raw = scripted.features[raw_start:]
    fits = scripted.fits[fit_start:]
    assert [len(x) for _, x in raw] == [9] * 8
    assert [len(x) for x, _, _ in fits] == [9, 9, 9, 18, 9, 18]
    assert _same_value(fits[4][1], packets[3].targets)
    assert _same_value(fits[5][1][:9], packets[3].targets)
    assert _same_value(fits[5][1][9:], packets[1].targets)
    return prefix, raw, fits[4:]


def test_future_red_action_is_invisible_until_delayed_joint_release(scripted):
    rng = deepcopy(np.random.get_state())
    root = RecurrentReadoutLearner(RecurrentReadoutPolicy(joint_episodes=True))
    initial = root.snapshot_state()
    first = (_arrival(1, "A", "blue"), _arrival(2, "A", "red"), _arrival(3, "B", "blue"))
    red = _arrival(4, "B", "red")
    changed = replace(
        red, transitions=(replace(red.transitions[0], action=6), *red.transitions[1:])
    )

    left = _arm(root.fork(), tuple(_batch(item) for item in (*first, red)), scripted)
    right = _arm(root.fork(), tuple(_batch(item) for item in (*first, changed)), scripted)
    assert _same_value(left[:2], right[:2])
    for (_, before, _), (_, after, _) in zip(left[2], right[2], strict=True):
        assert (before[0, 0], after[0, 0]) == (0, 6)
        assert _same_value(before[1:], after[1:])
    assert _same_value(root.snapshot_state(), initial)
    assert _same_value(np.random.get_state(), rng)

"""Invented complete TRAIN wires only. Stop at selection, before any learner or fit."""

import pytest

from src.app.context_joint_rehearsal import RecurrentJointReplayPolicy, prepare_recurrent_rehearsal
from src.core.circadian_predictive_coding import ReplayRetentionBudget
from src.core.demonstration_episode import (
    DemonstrationEpisode,
    DemonstrationTransition,
    EpisodeReplaySchema,
    decode_episode,
    encode_episode,
)
from src.core.replay_retention import ReplayRetentionPolicy
from src.core.shared_replay_schedule import SharedReplayBuffer


def episode(identifier, *, blue=True, marker=-1.0, action=0):
    # All later frames are blank. Only the initial public color selects a cue.
    blank = (-1.0,) * 148
    initial = (0.2, -0.2 if blue else -1.0, -1.0, marker) + (-1.0,) * 144
    rows = tuple(
        DemonstrationTransition(
            step,
            initial if step == 0 else blank,
            action if step == 15 else 0,
            0.0,
            blank,
            step == 15,
            7,
        )
        for step in range(16)
    )
    return DemonstrationEpisode(identifier, "bank", "train", rows, 7)


def select(current, prior, *, row_limit=48, episode_limit=3):
    schema = EpisodeReplaySchema(148, 16, 7)
    bank = SharedReplayBuffer(
        schema.encoded_dim, ReplayRetentionBudget(6, 234432), ReplayRetentionPolicy("recent_fifo")
    )
    for item in prior:
        bank.observe_train_batch(*encode_episode(item, schema))
    original = bank.retained_order_ids
    assert len(original) == len(prior)
    assert bank.retention.retained_bytes == 39072 * len(prior)
    chosen, pool, detail = prepare_recurrent_rehearsal(
        RecurrentJointReplayPolicy(episode_limit), schema, bank.select_recent(6), current, row_limit
    )
    assert bank.retained_order_ids == original
    # Refuse an oversized selection before any extra readback work.
    wires = chosen.training_batches()
    expected = 0 if len(prior) == 1 else min(episode_limit, row_limit // 16) - 1
    assert len(wires) == len(chosen.sample_ids) == expected
    restored = tuple(decode_episode(*wire, schema) for wire in wires)
    assert restored == pool[1:]
    return original, chosen.sample_ids, pool, detail


def test_new_identity_alone_does_not_enable_rehearsal():
    _, selected, pool, detail = select(episode("current"), (episode("earlier"),))
    assert selected == pool == ()
    assert detail is None


@pytest.mark.parametrize("blue", [True, False])
def test_three_full_episodes_keep_newest_distinct_content_for_initial_public_cue(blue):
    current = episode("current", blue=blue)
    # The oldest eligible episode differs only by input. The newer eligible
    # episode differs only by its final action. Both must remain eligible.
    older = episode("older", blue=blue, marker=-0.8)
    newer = episode("newer", blue=blue, action=1)
    prior = (
        older,
        episode("alias-of-newer", blue=blue, action=1),
        newer,
        episode("opposite", blue=not blue, action=2),
        episode("current", blue=blue, action=3),
        episode("alias-of-current", blue=blue),
    )
    ids, selected, pool, detail = select(current, prior)
    assert selected == (ids[2], ids[0])
    assert pool == (current, newer, older)
    assert pool[0] is current
    assert detail == {
        "current_episode_id": "current",
        "retained_episode_ids": ["newer", "older"],
        "current_packet_rows": 16,
        "retained_train_rows_used": 32,
        "total_fit_rows": 48,
        "feature_resets": 3,
    }


@pytest.mark.parametrize("row_limit,episode_limit", [(47, 3), (48, 2)])
def test_either_limit_preserves_whole_newest_match(row_limit, episode_limit):
    current = episode("current")
    newer = episode("newer", action=2)
    ids, selected, pool, detail = select(
        current,
        (episode("older", action=1), newer),
        row_limit=row_limit,
        episode_limit=episode_limit,
    )
    assert selected == (ids[1],)
    assert pool == (current, newer)
    assert detail is not None
    assert detail["retained_train_rows_used"] == 16
    assert detail["total_fit_rows"] == 32 and detail["feature_resets"] == 2

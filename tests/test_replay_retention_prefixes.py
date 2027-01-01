"""Check streaming retention against whole-prefix selections without training."""

from collections import Counter
from hashlib import sha256

import numpy as np
import pytest

from src.core.circadian_predictive_coding import (
    CircadianPredictiveCodingNetwork,
    ReplayRetentionBudget,
    replay_sample_id,
)
from src.core.replay_retention import ReplayRetentionPolicy


POLICIES = (
    ReplayRetentionPolicy("content_hash"),
    ReplayRetentionPolicy("recent_fifo"),
    ReplayRetentionPolicy("seeded_reservoir", seed=347),
)


def _expected(prefix: list[str], capacity: int, policy: ReplayRetentionPolicy) -> tuple[str, ...]:
    # Why: sort the entire observed set, independently of incremental eviction.
    if policy.name == "recent_fifo":
        return tuple(reversed(list(dict.fromkeys(reversed(prefix)))[:capacity]))
    if policy.name == "content_hash":
        return tuple(sorted(set(prefix))[:capacity])
    assert policy.seed is not None
    salt = b"numpy_replay_bottom_k_v1" + policy.seed.to_bytes(8, "little")
    return tuple(
        sorted(set(prefix), key=lambda key: (sha256(salt + bytes.fromhex(key)).digest(), key))[
            :capacity
        ]
    )


def _network(budget, policy):
    model = CircadianPredictiveCodingNetwork(input_dim=2, hidden_dim=4, seed=17)
    model.configure_replay_retention(budget, policy=policy)
    return model


@pytest.mark.parametrize("policy", POLICIES, ids=lambda p: p.name)
@pytest.mark.parametrize("row_cap,byte_cap", [(1, 23), (2, 240), (7, 95), (4, 96)])
@pytest.mark.parametrize("reverse", [False, True])
def test_retention_matches_every_arrived_prefix_across_restores(policy, row_cap, byte_cap, reverse):
    budget = ReplayRetentionBudget(row_cap, byte_cap)
    model = _network(budget, policy)
    rng = np.random.default_rng(179)
    features = rng.normal(size=(9, 2))
    features[1] = features[0]  # same observations with distinct labels must not alias
    labels = (np.arange(9) % 2).astype(np.float64).reshape(-1, 1)
    order = np.concatenate(([0, 1, 0], rng.permutation(9), rng.integers(0, 9, size=12)))
    if reverse:
        order = order[::-1]
    capacity = min(row_cap, byte_cap // 24)
    prefix: list[str] = []
    for step, indices in enumerate(np.split(order, [3, 5, 11, 12, 19])):
        x, y = features[indices], labels[indices]
        prefix.extend(replay_sample_id(x[i : i + 1], y[i : i + 1]) for i in range(len(indices)))
        model._store_replay_snapshot(x, y)
        x.fill(42.0)
        y.fill(42.0)
        if step in (1, 4):
            saved = model.snapshot_state()
            model = _network(budget, policy)
            model.restore_state(saved)
            for row in saved.state["_replay_memory"]:
                row.input_batch.fill(99.0)
                row.target_batch.fill(99.0)
        oracle = _expected(prefix, capacity, policy)
        retained = model.get_replay_retention()
        assert retained.sample_ids == tuple(sorted(oracle))
        assert retained.example_count == len(oracle)
        assert retained.retained_bytes == len(oracle) * 24
        if policy.name == "recent_fifo":
            assert model.get_replay_retained_order_ids() == oracle
        if policy.name != "content_hash":
            exposure = model.get_replay_exposure()
            counts = Counter(prefix)
            assert exposure.observed_ids == tuple(sorted(counts))
            assert exposure.duplicate_occurrences == len(prefix) - len(counts)
            assert exposure.duplicate_ids == tuple(sorted(k for k, v in counts.items() if v > 1))
            assert exposure.replay_updates == 0 and not exposure.exposed_ids


@pytest.mark.parametrize("policy", POLICIES, ids=lambda p: p.name)
def test_duplicate_checkpoint_cannot_replace_a_live_retained_prefix(policy):
    model = _network(ReplayRetentionBudget(3, 72), policy)
    model._store_replay_snapshot(np.eye(2), np.array([[0.0], [1.0]]))
    before = model.get_replay_retention()
    saved = model.snapshot_state()
    rows = saved.state["_replay_memory"]
    rows.append(rows[0])
    with pytest.raises(ValueError, match="replay exceeds"):
        model.restore_state(saved)
    assert model.get_replay_retention() == before

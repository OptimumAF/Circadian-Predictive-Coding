"""The existing one-event sleep port replaces at most one owned unit."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from src.adapters.coupled_learners import CoupledLearner
from src.adapters.coupled_renewal_action import RenewalActionLearner
from src.app.coupled_attribution import _same_value
from src.core.coupled_predictive_coding import CoupledPredictiveCodingNetwork
from src.core.coupled_unit_renewal import RenewalPolicy, RenewalResult
from src.core.renewable_coupled_predictive_coding import (
    RenewableCoupledCircadianPredictiveCodingNetwork,
    RenewableCoupledPredictiveCodingNetwork,
)


def _native(cpc=False, limit=3):
    cls = (
        RenewableCoupledCircadianPredictiveCodingNetwork
        if cpc
        else RenewableCoupledPredictiveCodingNetwork
    )
    model = cls(2, (3, 4), seed=19, renewal_policy=RenewalPolicy(1, 1e6, limit))
    return CoupledLearner(model, learning_rate=0.03, inference_steps=2, inference_learning_rate=0.1)


def _batch():
    return np.array([[0.4, -0.2], [-0.1, 0.6]]), np.array([[1.0], [0.0]])


@pytest.mark.parametrize("cpc", [False, True])
def test_full_private_preparation_matches_direct_single_renewal_and_continues(cpc):
    source = _native(cpc)
    initial = source.snapshot_state()
    candidate = RenewalActionLearner(source)
    direct = source.fork()
    for active in (candidate, direct):
        active.train_batch(*_batch())
    before = candidate.snapshot_state()
    original = deepcopy(before)
    expected = direct.renew_units(1)
    assert len(expected.indices) == 1
    proposal = candidate.prepare_component_sleep(before)
    assert proposal.diagnostic.value == 1
    assert _same_value(proposal.state, direct.snapshot_state())
    assert _same_value(initial, source.snapshot_state())
    assert _same_value(before, original) and _same_value(original, candidate.snapshot_state())
    assert not np.shares_memory(
        before.parameters.output_weight, proposal.state.parameters.output_weight
    )
    candidate.restore_state(proposal.state)
    proposal.state.parameters.output_weight.fill(555.0)
    candidate.train_batch(*_batch())
    direct.train_batch(*_batch())
    assert _same_value(candidate.snapshot_state(), direct.snapshot_state())
    np.testing.assert_array_equal(candidate.predict(_batch()[0]), direct.predict(_batch()[0]))


def test_refuse_nonrenewable_or_disabled_policy_and_stale_candidate():
    ordinary = CoupledLearner(
        CoupledPredictiveCodingNetwork(2, (3,), 17),
        learning_rate=0.03,
        inference_steps=2,
        inference_learning_rate=0.1,
    )
    with pytest.raises(ValueError, match="renewable"):
        RenewalActionLearner(ordinary)
    with pytest.raises(ValueError, match="disabled"):
        RenewalActionLearner(_native(limit=0))
    learner = RenewalActionLearner(_native())
    stale = learner.snapshot_state()
    learner.train_batch(*_batch())
    current = learner.snapshot_state()
    for bad in (stale, replace(current, renewal_policy=RenewalPolicy(1, 1e6, 1))):
        with pytest.raises(ValueError, match="current complete"):
            learner.prepare_component_sleep(bad)
    assert _same_value(current, learner.snapshot_state())


@pytest.mark.parametrize(
    "fault", ["wrong_ids", "extra", "missing", "incoming", "unrelated", "ineligible"]
)
def test_reject_foreign_work_before_publication(monkeypatch, fault):
    learner = RenewalActionLearner(_native())
    if fault != "ineligible":
        learner.train_batch(*_batch())
    before = learner.snapshot_state()
    original = CoupledLearner.renew_units

    def corrupt(private, maximum):
        assert maximum == 1
        if fault == "missing":
            result = original(private.fork(), 1)
        else:
            result = original(private, 2 if fault == "extra" else 1)
        if fault == "wrong_ids":
            return RenewalResult(result.indices, result.old_unit_ids, (999,))
        if fault in ("unrelated", "ineligible", "incoming"):
            state = private.snapshot_state()
            if fault == "incoming":
                state.parameters.hidden_weights[-1][0, result.indices[0]] += 1.0
            else:
                state.parameters.output_bias[0, 0] += 1.0
            private.restore_state(state)
        return result

    monkeypatch.setattr(CoupledLearner, "renew_units", corrupt)
    with pytest.raises(ValueError, match="renewal (receipt|state|changed)"):
        learner.prepare_component_sleep(before)
    assert _same_value(learner.snapshot_state(), before)

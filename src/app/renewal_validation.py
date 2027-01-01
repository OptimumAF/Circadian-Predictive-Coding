"""Check a private renewal proposal before the actor/shadow boundary publishes it.

The caller owns selection, charging and receipt checks. This verifier reads no
stream data and never invokes the learner or advances a shared generator.
"""

from copy import deepcopy
from dataclasses import replace
from math import sqrt

import numpy as np

from src.app.owned_state_comparison import _same_value
from src.core.renewable_coupled_predictive_coding import RenewableCoupledSnapshot


def verify_renewal_snapshot(
    before: RenewableCoupledSnapshot, after: RenewableCoupledSnapshot, indices: tuple[int, ...]
) -> None:
    """Reconstruct the permitted changes from the original candidate and ordered selection."""
    if not indices:
        if not _same_value(before, after):
            raise ValueError("ineligible renewal changed the candidate")
        return
    expected = deepcopy(before)
    history, policy = expected.unit_history, expected.renewal_policy
    if history is None or policy is None:
        raise ValueError("missing renewal history or policy")
    incoming = expected.parameters.hidden_weights[-1]
    for identity, i in enumerate(indices, start=history.next_unit_id):
        history.unit_ids[i] = identity
        history.update_age[i] = history.importance_ema[i] = 0
        # Why reconstruct the draw here: a correct receipt can accompany the
        # wrong weights. Each new ID has a deterministic private generator.
        rng = np.random.default_rng(np.random.SeedSequence([policy.seed, identity]))
        incoming[:, i] = rng.normal(0.0, 1 / sqrt(len(incoming)), size=len(incoming))
        expected.parameters.hidden_biases[-1][0, i] = 0
        expected.parameters.output_weight[i, :] = 0
        if expected.wake_state is not None:
            expected.wake_state.chemical_state[i] = 0
            expected.wake_state.plasticity_state[i] = 1
    expected = replace(
        expected, unit_history=replace(history, next_unit_id=history.next_unit_id + len(indices))
    )
    if not _same_value(expected, after):
        raise ValueError("renewal state differs from selected units")

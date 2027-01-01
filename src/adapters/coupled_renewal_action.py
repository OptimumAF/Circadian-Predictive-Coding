"""Opt an owned renewable PC or CPC candidate into one-unit sleep actions.

The existing sharing gate spends one sleep admission before preparation.
Only the actor/shadow runtime commits the proposed complete snapshot.
"""

from copy import deepcopy
from dataclasses import replace
from math import sqrt

import numpy as np

from src.adapters.coupled_learners import CoupledLearner
from src.app.coupled_attribution import _same_value
from src.core.actor_ports import ConsolidatedState
from src.core.coupled_energy import Array
from src.core.coupled_unit_renewal import RenewalResult, select_renewal_indices
from src.core.learner_ports import TrainingDiagnostic
from src.core.renewable_coupled_predictive_coding import RenewableCoupledSnapshot


class RenewalActionLearner:
    """Owner-selected sleep port. No controller-supplied reset options or callbacks."""

    def __init__(self, learner: CoupledLearner) -> None:
        if type(learner) is not CoupledLearner:
            raise ValueError("expected an exact coupled learner")
        self._learner = learner.fork()
        self._policy = self.snapshot_state().renewal_policy
        self.validate_component_sleep()

    def fork(self) -> "RenewalActionLearner":
        return RenewalActionLearner(self._learner)

    def predict(self, features: Array) -> Array:
        return self._learner.predict(features)

    def train_batch(self, features: Array, targets: Array) -> TrainingDiagnostic:
        return self._learner.train_batch(features, targets)

    def snapshot_state(self) -> RenewableCoupledSnapshot:
        state = self._learner.snapshot_state()
        if type(state) is not RenewableCoupledSnapshot:
            raise ValueError("unit renewal requires a renewable coupled snapshot")
        return state

    def restore_state(self, snapshot: RenewableCoupledSnapshot) -> None:
        self._learner.restore_state(snapshot)

    def validate_component_sleep(self) -> None:
        # Deferrals must not fork a model or read the candidate's payload.
        if self._policy is None or self._policy.max_per_event == 0:
            raise ValueError("renewal is disabled by the owner policy")

    def prepare_component_sleep(
        self, state: RenewableCoupledSnapshot
    ) -> ConsolidatedState[RenewableCoupledSnapshot]:
        self.validate_component_sleep()
        if type(state) is not RenewableCoupledSnapshot or not _same_value(
            state, self.snapshot_state()
        ):
            raise ValueError("renewal requires the current complete candidate")
        history, policy = state.unit_history, state.renewal_policy
        if history is None or policy is None or policy != self._policy:
            raise ValueError("renewal history or owner policy changed")
        indices = select_renewal_indices(history, policy, 1)
        expected = RenewalResult(
            indices,
            tuple(int(history.unit_ids[i]) for i in indices),
            (history.next_unit_id,) if indices else (),
        )
        # Cap the actual native operation even if the original policy permits more.
        private = self.fork()
        result = private._learner.renew_units(1)
        if type(result) is not RenewalResult or replace(result) != expected:
            raise ValueError("renewal receipt differs from selected unit")
        proposal = private.snapshot_state()
        self._verify_replacement(state, proposal, indices)
        return ConsolidatedState(
            proposal, TrainingDiagnostic("coupled_unit_renewal_count_v1", float(len(indices)))
        )

    @staticmethod
    def _verify_replacement(
        before: RenewableCoupledSnapshot, after: RenewableCoupledSnapshot, indices: tuple[int, ...]
    ) -> None:
        if not indices:
            if not _same_value(before, after):
                raise ValueError("ineligible renewal changed the candidate")
            return
        # Only the selected incoming weights are sampled. Every other change
        # follows from the original state and the new unit's identity.
        (i,) = indices
        expected = deepcopy(before)
        history = expected.unit_history
        if history is None:
            raise ValueError("missing renewable unit history")
        history.unit_ids[i] = history.next_unit_id
        history.update_age[i] = history.importance_ema[i] = 0
        expected = replace(
            expected, unit_history=replace(history, next_unit_id=history.next_unit_id + 1)
        )
        policy = before.renewal_policy
        if policy is None:
            raise ValueError("missing renewal policy")
        incoming = expected.parameters.hidden_weights[-1]
        # Reconstruct only the per-ID draw, without advancing any shared generator.
        rng = np.random.default_rng(np.random.SeedSequence([policy.seed, history.next_unit_id]))
        incoming[:, i] = rng.normal(0.0, 1 / sqrt(len(incoming)), size=len(incoming))
        expected.parameters.hidden_biases[-1][0, i] = 0
        expected.parameters.output_weight[i, 0] = 0
        if expected.wake_state is not None:
            expected.wake_state.chemical_state[i] = 0
            expected.wake_state.plasticity_state[i] = 1
        if not _same_value(expected, after):
            raise ValueError("renewal state differs from selected unit")

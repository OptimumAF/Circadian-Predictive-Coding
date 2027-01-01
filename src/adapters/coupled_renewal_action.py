"""Opt an owned renewable PC or CPC candidate into one-unit sleep actions.

The existing sharing gate spends one sleep admission before preparation.
Only the actor/shadow runtime commits the proposed complete snapshot.
"""

from dataclasses import replace

from src.adapters.coupled_learners import CoupledLearner
from src.app.owned_state_comparison import _same_value
from src.app.renewal_validation import verify_renewal_snapshot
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
        verify_renewal_snapshot(state, proposal, indices)
        return ConsolidatedState(
            proposal, TrainingDiagnostic("coupled_unit_renewal_count_v1", float(len(indices)))
        )

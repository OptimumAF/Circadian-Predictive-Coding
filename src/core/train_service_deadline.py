"""Optional causal deadline for an ordinary simulated TRAIN FIFO.

The queue owner supplies the current head and permissions. No executor, budget
mutation, acknowledgement, retry loop or access to later packets lives here.
"""

from dataclasses import dataclass
from typing import cast, get_args

from src.core.contextual_controller import ARMS, training_context
from src.core.experience import require_identifier, require_tick
from src.core.reference_controller import (
    ArrivedTrainingFeedback,
    ReferenceDecision,
    ReferenceObservation,
)
from src.core.resource_sharing import DeferReason


@dataclass(frozen=True)
class SimulatedService:
    decision: "ServiceDecision"
    status: str
    deferred_reason: str | None
    wake_charges: int
    attempted_rows: int
    completed_updates: int | None


@dataclass(frozen=True)
class ServiceDecision:
    tick: int
    sample_id: str | None
    age: int | None
    original: ReferenceDecision
    action_id: str
    reason: str
    override: bool
    credit_expired: bool
    remaining_wake: int
    training_allowed: bool
    examples: int

    def simulate(self, outcome: str | None = None) -> SimulatedService:
        """Describe one scripted admission after selection, without calling a learner."""
        if self.action_id == "wait":
            if outcome is not None:
                raise ValueError("wait cannot receive a wake outcome")
            return SimulatedService(self, "wait", None, 0, 0, 0)
        if type(outcome) is not str:
            raise ValueError("wake requires an explicit simulated outcome")
        # The gate can pause after selection, including during a resource probe.
        if outcome in get_args(DeferReason):
            return SimulatedService(self, "deferred", outcome, 0, 0, 0)
        if outcome == "applied":
            return SimulatedService(self, outcome, None, 1, self.examples, 1)
        if outcome == "return_unknown":
            return SimulatedService(self, outcome, None, 1, self.examples, None)
        raise ValueError("unsupported simulated outcome")


def service_deadline(
    observation: ReferenceObservation,
    original: ReferenceDecision,
    *,
    training_allowed: bool,
    credit_expires_at: int,
) -> ServiceDecision:
    """Request one ordinary wake from age one, subject to exclusive credit expiry."""
    context = training_context(observation)
    if type(original) is not ReferenceDecision or type(original.action_id) is not str:
        raise ValueError("expected an ordinary wait/wake1 decision")
    if original.action_id not in ARMS or type(training_allowed) is not bool:
        raise ValueError("unsupported action or permission")
    require_identifier(original.reason, "original reason")
    require_tick(credit_expires_at, "credit_expires_at")
    head = cast(ArrivedTrainingFeedback | None, observation.feedback)  # checked by training_context
    if (head is None) != (observation.ready_updates == 0):
        raise ValueError("exactly one head observation required for a nonempty FIFO")
    age = None if head is None else observation.tick - head.arrived_at
    expired = observation.tick >= credit_expires_at
    action = "wait"
    override = False
    if head is None:
        reason = "empty"
    elif not training_allowed:
        reason = "training_denied"
    elif expired:
        reason = "credit_expired"
    elif observation.remaining_wake == 0:
        reason = "credit_exhausted"
    elif original.action_id == "wake1":
        action, reason = "wake1", "policy"
    elif context == "mistakes" and age is not None and age >= 1:
        # Use arrival time so a packet delayed behind other heads keeps its age.
        action, reason, override = "wake1", "deadline", True
    else:
        reason = "policy"
    return ServiceDecision(
        observation.tick,
        None if head is None else head.sample_id,
        age,
        original,
        action,
        reason,
        override,
        expired,
        observation.remaining_wake,
        training_allowed,
        0 if head is None else head.examples,
    )

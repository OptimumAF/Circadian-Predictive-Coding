"""Stable local serving with exclusively mutated, detached candidate state.

Inputs: a trusted owned-fork learner, versions, clocks/budget and arrived training
events or detached-state consolidation transforms. Outputs: versioned owned actor
predictions, candidate snapshots and committed-work receipts. No promotion,
rollback, background worker, latency scheduler or scientific authority lives here.
"""

from contextlib import contextmanager
from copy import deepcopy
from threading import Lock
from typing import Callable, ContextManager, Generic, Iterator, TypeVar
from weakref import ref

from src.app.experience_inbox import ExperienceInbox
from src.core.native_update_origin import NativeUpdateObserver
from src.app.toy_execution_budget import ToyBudgetSession
from src.app.payload_ownership import PayloadOwnershipRegistry, lease_payload_lock
from src.core.payload_ownership import PayloadReferences
from src.core.actor_ports import (
    AppliedConsolidation,
    CandidateState,
    ConsolidatedState,
    ForkableLearner,
    VersionedPrediction,
    VersionedState,
)
from src.core.experience import (
    AppliedExperience,
    EventClock,
    Experience,
    LabelArrival,
    require_identifier,
    require_training_role,
)
from src.core.consolidation_cursor import ConsolidationCursor

Features = TypeVar("Features")
Targets = TypeVar("Targets")
Prediction = TypeVar("Prediction")
State = TypeVar("State")
Result = TypeVar("Result")


class _RuntimeLineage:
    """Keep the original sharing and publication identities across owner changes.

    A second wrapper can have a fresh decision ledger. Keep the initial binding
    after expiry without retaining a retired owner or its payload.
    """

    def __init__(self) -> None:
        self._sharing: tuple[ref, ref] | None = None
        self._publication: tuple[ref, ref, tuple[ref, ref] | None] | None = None
        self._lock = Lock()

    def bind_sharing(self, shared, gate) -> None:
        with self._lock:
            if self._sharing is None:
                self._sharing = (ref(shared), ref(gate))

    def require_sharing(self, shared, gate) -> None:
        original = self._sharing
        if original is None or original[0]() is not shared or original[1]() is not gate:
            raise ValueError("handoff authority changed from the original sharing wrapper and gate")

    def bind_publication(self, owner) -> Callable[[object], None]:
        # Pin the original wrapper before any model callback can create an alias.
        sharing, issuer = self._sharing, ref(owner)

        def record(receipt: object) -> None:
            self._publication = (issuer, ref(receipt), sharing)

        return record

    def require_publication(self, owner, receipt) -> None:
        pin = self._publication
        if (
            pin is None
            or pin[0]() is not owner
            or pin[1]() is not receipt
            or pin[2] is None
            or pin[2] is not self._sharing
        ):
            raise ValueError("candidate start requires the original published owner and wrapper")


class StableActor(Generic[Features, Targets, Prediction, State]):
    """Own a serving fork; serialize prediction internals and detach results."""

    def __init__(
        self, learner: ForkableLearner[Features, Targets, Prediction, State], *, version: str
    ) -> None:
        require_identifier(version, "actor_version")
        self._learner = learner.fork()
        if self._learner is learner:
            raise ValueError("actor fork must be distinct from its source")
        self._version = version
        self._read_gate = Lock()
        self._payload_ready = True
        self._payload_registry = PayloadOwnershipRegistry()
        self._payload_registry.enroll("actor", self)

    def _payload_exclusive(self) -> ContextManager[None]:
        return lease_payload_lock(self._read_gate, "actor")

    def _payload_references(self) -> PayloadReferences:
        return PayloadReferences(models=(self._learner,))

    @property
    def version(self) -> str:
        return self._version

    def _owns(self, learner: object) -> bool:
        return self._learner is learner

    def predict(self, features: Features) -> VersionedPrediction[Prediction]:
        with self._read_gate:
            lifecycle = self._payload_registry._lifecycle
            if lifecycle is not None:
                lifecycle._require_access()
            owned_features = deepcopy(features)
            if lifecycle is not None:
                lifecycle._require_access()
            prediction = self._learner.predict(owned_features)
            if lifecycle is not None:
                lifecycle._require_access()
            result = VersionedPrediction(self._version, deepcopy(prediction))
            # Trusted copying/prediction callbacks can advance the original clock.
            if lifecycle is not None:
                lifecycle._require_access()
            return result

    def snapshot_state(self) -> VersionedState[State]:
        with self._read_gate:
            if self._payload_registry._lifecycle is not None:
                self._payload_registry._lifecycle._require_access()
            return VersionedState(self._version, deepcopy(self._learner.snapshot_state()))

    def snapshot_state_if_idle(self) -> VersionedState[State]:
        """Refuse contention instead of waiting while another owner is leased."""
        with self._payload_exclusive():
            if self._payload_registry._lifecycle is not None:
                self._payload_registry._lifecycle._require_access()
            return VersionedState(self._version, deepcopy(self._learner.snapshot_state()))


class ActorShadowRuntime(Generic[Features, Targets, Prediction, State]):
    # Preserve the ordinary TRAIN owner's exact supported capture schema/bytes;
    # explicit probe scopes add fields and remain ineligible for managed capture.
    @property
    def _training_role(self) -> str:
        return vars(self).get("_training_role", "train")

    @_training_role.setter
    def _training_role(self, value: str) -> None:
        if type(value) is str and value == "train" and "_training_role" not in vars(self):
            return
        vars(self)["_training_role"] = value

    @property
    def _original_training_role(self) -> str:
        return vars(self).get("_original_training_role", "train")

    @_original_training_role.setter
    def _original_training_role(self, value: str) -> None:
        if type(value) is str and value == "train" and "_original_training_role" not in vars(self):
            return
        vars(self)["_original_training_role"] = value

    def __init__(
        self,
        learner: ForkableLearner[Features, Targets, Prediction, State],
        *,
        actor_version: str,
        candidate_version: str,
        clock: EventClock,
        budget: ToyBudgetSession,
        max_experiences: int = 1024,
        max_consolidations: int = 8,
        actor: StableActor[Features, Targets, Prediction, State] | None = None,
        training_role: str = "train",
    ) -> None:
        self._training_role = self._original_training_role = require_training_role(training_role)
        if self._training_role == "probe_train" and (
            type(max_experiences) is not int
            or not 1 <= max_experiences <= 16
            or type(budget) is not ToyBudgetSession
            or budget.budget.max_training_updates != max_experiences
            or budget.updates_completed != 0
            or budget.replay_examples_completed != 0
            or actor is not None
        ):
            raise ValueError("probe runtime requires a fresh bounded independent owner")
        self._payload_ready = False
        self._payload_lineage = _RuntimeLineage()
        require_identifier(actor_version, "actor_version")
        require_identifier(candidate_version, "candidate_version")
        if actor_version == candidate_version:
            raise ValueError("actor and candidate versions must differ")
        if type(max_consolidations) is not int or max_consolidations < 0:
            raise ValueError("max_consolidations must be a nonnegative integer")
        self._validate_budget(budget)
        budget.before_sleep()
        if actor is not None and actor.version != actor_version:
            raise ValueError("supplied actor version must match candidate base")
        self._actor = actor if actor is not None else StableActor(learner, version=actor_version)
        # Why: charge ownership enrollment before a new candidate native fork.
        self._actor._payload_registry.enroll("candidate", self)
        self._base_actor_version = actor_version
        self._candidate = learner.fork()
        if self._candidate is learner or self._actor._owns(self._candidate):
            raise ValueError("candidate fork must be distinct from source and actor")
        self._inbox = ExperienceInbox(
            self._candidate,
            clock=clock,
            budget=budget,
            learner_version=candidate_version,
            max_experiences=max_experiences,
            training_role=self._training_role,
        )
        self._budget, self._candidate_version = budget, candidate_version
        self._consolidation_limit = max_consolidations
        self._attempted_ids: set[str] = set()
        self._consolidations: list[AppliedConsolidation] = []
        self._stopped = False
        self._retired, self._revision = False, 0
        self._write_gate = Lock()
        budget.before_final()
        self._payload_ready = True

    def _payload_exclusive(self) -> ContextManager[None]:
        return self._exclusive()

    def _payload_references(self) -> PayloadReferences:
        return PayloadReferences(models=(self._candidate,), inboxes=(self._inbox,))

    @staticmethod
    def _validate_budget(budget: ToyBudgetSession) -> None:
        if type(budget) is not ToyBudgetSession:
            raise ValueError("actor/shadow runtime requires ToyBudgetSession")
        if (
            budget.budget.max_hidden_width is not None
            or budget.budget.max_replay_examples is not None
        ):
            raise ValueError("actor/shadow runtime does not enforce width or replay limits")
        if budget.budget.max_process_rss_bytes is not None and budget.process_rss_sampler is None:
            raise ValueError("actor/shadow RSS budget requires an attached sampler")

    @property
    def actor(self) -> StableActor[Features, Targets, Prediction, State]:
        return self._actor

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        # Why: candidate contention/reentrance is an explicit refusal; serving
        # never waits on this lock, even during native update/restore failures.
        acquired_gate = self._write_gate
        if not acquired_gate.acquire(blocking=False):
            raise ValueError("candidate is busy; nested or concurrent operations are unsupported")
        try:
            yield
        finally:
            acquired_gate.release()

    def _require_open(self) -> None:
        if (
            require_training_role(self._training_role) != self._original_training_role
            or self._inbox._training_role != self._original_training_role
            or self._inbox._original_training_role != self._original_training_role
        ):
            raise ValueError("candidate requires its original training role")
        self._inbox._require_training_scope()
        if (
            self._training_role == "probe_train"
            and self._actor._payload_registry._lifecycle is not None
        ):
            raise ValueError("probe runtime does not support managed lifecycle owners")
        if self._retired:
            raise ValueError("candidate owner is retired after checkpoint handoff")
        if self._stopped:
            raise ValueError("candidate is stopped after uncertain native mutation")
        if self._actor._payload_registry._lifecycle is not None:
            self._actor._payload_registry._lifecycle._require_access()

    def record_experience(self, source: Experience[Features]) -> None:
        with self._exclusive():
            self._require_open()
            self._revision += 1
            self._inbox.record_experience(source)

    def record_label(self, label: LabelArrival[Targets]) -> None:
        with self._exclusive():
            self._require_open()
            self._revision += 1
            self._inbox.record_label(label)

    def train_ready(
        self,
        *,
        max_updates: int | None = None,
        before_each_update: Callable[[], ContextManager[bool]] | None = None,
        native_observer: NativeUpdateObserver[Features, Targets] | None = None,
        learning_rate_multiplier: float = 1.0,
        gate_setting: str = "unchanged",
    ) -> tuple[AppliedExperience, ...]:
        with self._exclusive():
            self._require_open()
            self._revision += 1
            try:
                return self._inbox.drain(
                    max_updates=max_updates,
                    before_each_update=before_each_update,
                    native_observer=native_observer,
                    learning_rate_multiplier=learning_rate_multiplier,
                    gate_setting=gate_setting,
                )
            finally:
                self._stopped = self._inbox.stopped

    @property
    def applied_updates(self) -> tuple[AppliedExperience, ...]:
        with self._exclusive():
            return self._inbox.applied_updates

    @property
    def acknowledged_experiences(self):
        with self._exclusive():
            return self._inbox.acknowledged_experiences

    def acknowledge_ready(
        self, key, *, actor_version, learner_version, wake_updates, verify, require_actor=None
    ):
        """Verify current detached state and arrived TRAIN under one exclusive lease.

        Trusted verifier receives (candidate, source, label); it must be read-only.
        No prior scalar diagnostic authorizes consumption. Managed/probe/sleep
        owners are unsupported; their capture and consent contracts stay intact.
        An explicit actor guard may authenticate a previously observed publication
        without rebasing this candidate. It must pin the complete serving state
        and return its original (generation, version) before and after verification.
        """
        require_identifier(actor_version, "actor_version")
        require_identifier(learner_version, "learner_version")
        if not callable(verify) or type(wake_updates) is not int:
            raise ValueError("acknowledgement requires a verifier and exact update count")
        if require_actor is not None and not callable(require_actor):
            raise ValueError("acknowledgement publication guard must be callable")
        with self._exclusive():
            self._require_open()
            base_actor_version = self._base_actor_version
            actor_pin = None if require_actor is None else require_actor()
            if require_actor is not None and (
                type(actor_pin) is not tuple
                or len(actor_pin) != 2
                or type(actor_pin[0]) is not int
                or actor_pin[0] < 0
                or type(actor_pin[1]) is not str
                or actor_pin[1] != actor_version
            ):
                raise ValueError("acknowledgement requires an exact verified actor pin")
            if (
                self._training_role != "train"
                or self._base_actor_version != base_actor_version
                or self._actor._payload_registry._lifecycle is not None
                or self._consolidation_limit != 0
                or require_actor is None
                and actor_version != self._base_actor_version
                or actor_version != self._actor.version
                or learner_version != self._candidate_version
                or wake_updates != self._budget.updates_completed
            ):
                raise ValueError("acknowledgement requires the current unmanaged TRAIN candidate")
            self._budget.before_final()
            self._revision += 1
            revision = self._revision

            def verify_current(source, label):
                result = verify(self._snapshot_candidate(), source, label)
                self._require_open()
                # Why: the candidate lease alone does not pin the serving actor
                # across a verifier callback or a concurrent actor swap.
                if (
                    require_actor is None
                    and actor_version != self._base_actor_version
                    or actor_version != self._actor.version
                    or self._base_actor_version != base_actor_version
                    or learner_version != self._candidate_version
                    or wake_updates != self._budget.updates_completed
                    or revision != self._revision
                    or self._actor._payload_registry._lifecycle is not None
                    or require_actor is not None
                    and require_actor() != actor_pin
                ):
                    raise ValueError(
                        "acknowledgement candidate or serving source changed during proof"
                    )
                return result

            return self._inbox._acknowledge_ready(
                key,
                verify_current,
                actor_version=actor_version,
                revision=self._revision,
            )

    @property
    def applied_consolidations(self) -> tuple[AppliedConsolidation, ...]:
        with self._exclusive():
            return tuple(self._consolidations)

    def capture_consolidation_cursor(self) -> ConsolidationCursor:
        """Observe complete metadata under the original lease,including closed owners.

        Why:failed transforms consume IDs;uncertain mutation and retirement flags
        must survive observation. No native payload or live authority is copied.
        """
        if type(self) is not ActorShadowRuntime:
            raise ValueError("consolidation capture requires an exact supported owner")
        with self._exclusive():
            return deepcopy(self._read_consolidation_cursor())

    def _read_consolidation_cursor(self) -> ConsolidationCursor:
        """Internal trusted read while the original candidate lease is held.

        Why: common-owner capture already holds this nonreentrant lease. Bound
        original histories before sorting/copying; no native operation runs.
        """
        if type(self) is not ActorShadowRuntime:
            raise ValueError("consolidation capture requires an exact supported owner")
        if type(self._attempted_ids) is not set or type(self._consolidations) is not list:
            raise ValueError("consolidation owner histories differ from supported storage")
        if (
            type(self._consolidation_limit) is not int
            or not 0 <= self._consolidation_limit < 2**63
            or len(self._attempted_ids) > self._consolidation_limit
            or len(self._consolidations) > len(self._attempted_ids)
        ):
            raise ValueError("consolidation histories exceed original consumed allowance")
        for event in self._attempted_ids:
            require_identifier(event, "attempted consolidation")
        return ConsolidationCursor(
            1,
            self._base_actor_version,
            self._candidate_version,
            self._consolidation_limit,
            tuple(sorted(self._attempted_ids)),
            tuple(self._consolidations),
            self._stopped,
            self._retired,
            self._revision,
            self._payload_ready,
        )

    def candidate_snapshot(self) -> CandidateState[State]:
        with self._exclusive():
            self._require_open()
            return self._snapshot_candidate()

    def _snapshot_candidate(self) -> CandidateState[State]:
        return CandidateState(
            self._base_actor_version,
            self._candidate_version,
            deepcopy(self._candidate.snapshot_state()),
            self._budget.updates_completed,
            len(self._attempted_ids),
            len(self._consolidations),
        )

    def with_candidate_snapshot(
        self, operation: Callable[[CandidateState[State]], Result]
    ) -> Result:
        """Keep the candidate unchanged through a trusted approval/commit callback.

        Why: snapshot-then-commit without this lease races candidate training.
        The callback receives detached state and cannot access a native handle.
        """
        if not callable(operation):
            raise ValueError("candidate snapshot operation must be callable")
        with self._exclusive():
            self._require_open()
            return operation(self._snapshot_candidate())

    def _owns_candidate(self, learner: object) -> bool:
        return self._candidate is learner

    def _prepare_handoff(self, candidate, cursor, *, actor_version=None, candidate_version=None):
        """Materialize an independent owner under the caller's candidate lease.

        Why: constructors fork models and initialize cursors. This private path
        transfers complete validated history and retains the spent budget/clock.
        Publication and old-owner retirement belong to the checkpoint controller.
        """
        prepared = object.__new__(type(self))
        prepared._training_role = self._training_role
        prepared._original_training_role = self._original_training_role
        prepared._actor = self._actor
        prepared._base_actor_version = (
            self._base_actor_version if actor_version is None else actor_version
        )
        prepared._candidate = candidate
        prepared._candidate_version = (
            self._candidate_version if candidate_version is None else candidate_version
        )
        prepared._inbox = self._inbox._materialize_cursor(candidate, cursor)
        prepared._budget, prepared._consolidation_limit = self._budget, self._consolidation_limit
        prepared._attempted_ids = self._attempted_ids.copy()
        prepared._consolidations = deepcopy(self._consolidations)
        prepared._stopped, prepared._retired = self._stopped, False
        prepared._revision, prepared._write_gate = self._revision, Lock()
        prepared._payload_ready = False
        prepared._payload_lineage = self._payload_lineage
        self._actor._payload_registry.enroll("candidate", prepared)
        prepared._payload_ready = True
        return prepared

    def consolidate(
        self, event_id: str, operation: Callable[[State], ConsolidatedState[State]]
    ) -> AppliedConsolidation:
        with self._exclusive():
            self._require_open()
            self._revision += 1
            require_identifier(event_id, "consolidation event_id")
            if self._actor._payload_registry._lifecycle is not None:
                raise ValueError(
                    "managed retention does not support arbitrary consolidation transforms"
                )
            if not callable(operation):
                raise ValueError("consolidation operation must be callable")
            if event_id in self._attempted_ids:
                raise ValueError("duplicate consolidation event_id")
            if len(self._attempted_ids) >= self._consolidation_limit:
                raise ValueError("consolidation attempt quota exhausted")
            self._budget.before_sleep()
            # Charge before trusted code/copy, including failed transforms.
            self._attempted_ids.add(event_id)
            state = deepcopy(self._candidate.snapshot_state())
            result = operation(state)
            if type(result) is not ConsolidatedState:
                raise ValueError("consolidation must return ConsolidatedState")
            prepared = deepcopy(result.state)
            receipt = self._commit_consolidation(event_id, prepared, result)
            self._budget.before_final()
            return receipt

    def _commit_consolidation(
        self, event_id: str, prepared: State, result: ConsolidatedState[State]
    ) -> AppliedConsolidation:
        # Transform failures have not touched the private candidate. An
        # arbitrary restore failure may have; stop rather than retry it.
        try:
            self._candidate.restore_state(prepared)
        except BaseException:
            self._stopped = True
            raise
        receipt = AppliedConsolidation(
            event_id,
            self._base_actor_version,
            self._candidate_version,
            len(self._attempted_ids),
            result.diagnostic,
        )
        self._consolidations.append(receipt)
        return receipt


from src.app.expiry_release_proof import pin_release_methods as _pin_release_methods

_EXPIRY_ACTOR_RELEASE_PINS = _pin_release_methods(
    StableActor, ("_payload_exclusive", "_payload_references")
)
_EXPIRY_PROMOTABLE_LEASE_PINS = (_EXPIRY_ACTOR_RELEASE_PINS[0],)
_EXPIRY_CANDIDATE_RELEASE_PINS = _pin_release_methods(
    ActorShadowRuntime, ("_payload_exclusive", "_payload_references", "_exclusive")
)

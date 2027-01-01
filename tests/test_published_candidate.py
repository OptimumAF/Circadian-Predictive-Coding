"""Real ownership/guard/cursor transitions on scripted native learner ports."""

from copy import copy
from dataclasses import asdict, fields, replace

import pytest

from src.app.actor_shadow import ActorShadowRuntime
from src.app.candidate_checkpoint import CandidateCheckpointController
from src.app.resource_sharing import ResourceSharedRuntime, ServingPriorityGate
from src.app.serving_promotion import PromotableActor, ServingPromotionController
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.adaptation_action import AdaptationAction, AdaptationEnvelope
from src.core.experience import (
    Experience,
    ExperiencePermissions,
    LabelArrival,
    LogicalClock,
    AppliedExperience,
)
from src.core.inbox_cursor import InboxCursor, GenerationInboxCursor, validate_inbox_cursor
from src.core.learner_ports import TrainingDiagnostic
from src.core.resource_sharing import SharingLimits
from src.core.serving_ports import ServingConfiguration
from test_promotion_guard_evaluation import ScalarLearner, guards, make_evaluator, policy
from test_serving_promotion import digest

WORK = dict(owners=0, snapshots=0, trains=0, train_rows=0, predicts=0, predict_rows=0)


class Native(ScalarLearner):
    """Small literal state, no solver/forward/physics/random initialization."""

    def __init__(self, state):
        WORK["owners"] += 1
        assert WORK["owners"] <= 300
        super().__init__(state)

    def fork(self):
        return Native(self.state)

    def snapshot_state(self):
        WORK["snapshots"] += 1
        assert WORK["snapshots"] <= 12000
        return super().snapshot_state()

    def train_batch(self, features, targets):
        WORK["trains"] += 1
        WORK["train_rows"] += len(features)
        assert WORK["trains"] <= 120 and WORK["train_rows"] <= 1800
        self.state[0] = targets[0]
        return TrainingDiagnostic("scripted_no_numeric_work", 0.0)

    def predict(self, x):
        WORK["predicts"] += 1
        WORK["predict_rows"] += 1
        assert WORK["predicts"] <= 400
        return super().predict(x)


def queue(runtime, clock, index, target):
    version = runtime._base_actor_version
    runtime.record_experience(
        Experience(
            f"s{index}",
            f"e{index}",
            clock.now(),
            version,
            [0],
            "train",
            ExperiencePermissions(training=True),
        )
    )
    runtime.record_label(
        LabelArrival(f"l{index}", f"s{index}", f"e{index}", clock.now(), version, [target])
    )


def publish(controller, owner):
    ticket = controller.prepare(owner, *guards(), now=2, training_ids=frozenset())
    return controller.commit(owner, ticket)


def make_case(action_envelope=None, *, bind_before_publication=True):
    source = Native([0.5, 0.8])
    actor = PromotableActor(
        source,
        version="a0",
        configuration=ServingConfiguration(3, 2),
        feature_digest=digest,
        metadata={"scope": "literal"},
    )
    clock = LogicalClock(1)
    budget = ToyBudgetSession(
        ToyExecutionBudget(max_training_updates=4, max_wall_seconds=90), lambda: 0.0
    )
    old = ActorShadowRuntime(
        source,
        actor_version="a0",
        candidate_version="c0",
        clock=clock,
        budget=budget,
        actor=actor,
        max_experiences=4,
        max_consolidations=0,
    )
    gate = ServingPriorityGate(SharingLimits(1, 4, 1), resource_available=lambda: True)
    shared = (
        ResourceSharedRuntime(old, gate, action_envelope=action_envelope)
        if bind_before_publication
        else None
    )
    queue(old, clock, 0, 0.75)
    if shared is None:
        assert len(old.train_ready()) == 1
    else:
        first = (
            shared.train_ready()
            if action_envelope is None
            else shared.train_action("wake").training
        )
        assert len(first.updates) == 1
    evaluator = make_evaluator(build_learner=Native)
    controller = ServingPromotionController(
        actor, policy=policy(), evaluator=evaluator, build_learner=Native, state_digest=digest
    )
    receipt = publish(controller, old)
    if shared is None:
        shared = ResourceSharedRuntime(old, gate)
    gate.pause()
    return dict(
        source=source,
        actor=actor,
        clock=clock,
        budget=budget,
        old=old,
        gate=gate,
        shared=shared,
        controller=controller,
        receipt=receipt,
    )


@pytest.fixture
def case():
    return make_case()


@pytest.fixture
def wake_case():
    return make_case(
        AdaptationEnvelope((AdaptationAction("wait"), AdaptationAction("wake", 1)), 3, 2)
    )


def start(box):
    return box["controller"].start_candidate(box["shared"], box["receipt"], candidate_version="c1")


def test_should_start_from_current_actor_keep_charges_and_deploy_the_next_candidate(case):
    old = case["old"]
    before = old._inbox.capture_cursor()
    actor_before = case["actor"].serving_snapshot()
    gate_before = case["gate"].snapshot()
    new = start(case)
    assert case["shared"]._runtime is new and new.actor is case["actor"]
    assert new._budget is case["budget"] and new._inbox._clock is case["clock"]
    assert new._inbox._capacity == 3 and old._inbox._capacity == 4
    assert new.candidate_snapshot().state == actor_before.model_state == [0.75, 0.8]
    assert (
        new.candidate_snapshot().actor_version == "c0"
        and new.candidate_snapshot().learner_version == "c1"
    )
    assert (
        case["actor"].serving_snapshot() == actor_before and case["gate"].snapshot() == gate_before
    )
    case["gate"].resume()
    queue(new, case["clock"], 1, 0.95)
    result = case["shared"].train_ready()
    assert result.updates[0].update_number == 2
    assert case["budget"].updates_completed == 2 and case["gate"].snapshot().admitted_updates == 2
    assert case["shared"].predict([0]).prediction == [0.75]
    receipt = publish(case["controller"], new)
    assert receipt.actor_version == "c1" and receipt.generation == 2
    assert case["shared"].predict([0]).prediction == [0.95]
    assert old._inbox.capture_cursor() == before  # old total freezes at1, not live2
    assert case["source"].state == [0.5, 0.8]
    with pytest.raises(ValueError, match="retired"):
        old.train_ready()


def test_should_keep_paid_action_counts_and_serve_until_the_second_guarded_publication(wake_case):
    box = wake_case
    shared, gate, clock = box["shared"], box["gate"], box["clock"]
    old = box["old"]
    assert shared.train_action("wait").training.updates == ()
    before = shared.adaptation_snapshot()
    old_cursor = old._inbox.capture_cursor()
    new = start(box)
    assert shared.adaptation_snapshot() == before
    assert before.progress.decisions_attempted == 2 and before.progress.wake_admissions == 1
    assert new._budget is box["budget"] and new._inbox._clock is clock
    assert shared.predict([0]).prediction == [0.75]
    gate.resume()
    queue(new, clock, 1, 0.95)
    result = shared.train_action("wake")
    update = result.training.updates[0]
    assert (update.update_number, update.actor_version, update.learner_version) == (2, "c0", "c1")
    assert result.progress.decisions_attempted == result.progress.decisions_returned == 3
    assert result.progress.native_completions == result.progress.wake_admissions == 2
    assert gate.snapshot().admitted_updates == box["budget"].updates_completed == 2
    with pytest.raises(ValueError, match="decision quota exhausted"):
        shared.train_action("wait")
    assert shared.predict([0]).prediction == [0.75]
    assert publish(box["controller"], new).generation == 2
    assert shared.predict([0]).prediction == [0.95]
    assert old._inbox.capture_cursor() == old_cursor and box["source"].state == [0.5, 0.8]


@pytest.mark.parametrize("renew", ["same_gate", "fresh_gate", "fresh_actions"])
def test_should_refuse_alternate_wrapper_without_spending_original_start(wake_case, renew):
    from src.app.managed_record_capture import _runtime_schema

    original = wake_case["shared"]
    _runtime_schema(wake_case["old"])
    original.train_action("wait")
    paid = original.train_action("wait").progress
    gate = wake_case["gate"]
    if renew == "fresh_gate":
        gate = ServingPriorityGate(gate.snapshot().limits, resource_available=lambda: True)
        gate.pause()
    alias = ResourceSharedRuntime(
        wake_case["old"],
        gate,
        action_envelope=original.adaptation_snapshot().envelope
        if renew == "fresh_actions"
        else None,
    )
    assert alias.predict([0]).prediction == [0.75]
    before = WORK["owners"]
    with pytest.raises(ValueError, match="original sharing wrapper"):
        start(dict(wake_case, shared=alias))
    assert WORK["owners"] == before and not wake_case["old"]._retired
    assert start(wake_case) is original._runtime
    assert original.adaptation_snapshot().progress == paid
    with pytest.raises(ValueError, match="decision quota exhausted"):
        original.train_action("wait")


def test_should_keep_original_wrapper_through_later_guarded_handoffs(wake_case):
    shared = wake_case["shared"]
    current = start(wake_case)
    gate = wake_case["gate"]
    gate.resume()
    queue(current, wake_case["clock"], 1, 0.95)
    paid = shared.train_action("wake").progress
    publication = publish(wake_case["controller"], current)
    gate.pause()
    alias = ResourceSharedRuntime(current, gate)
    with pytest.raises(ValueError, match="original sharing wrapper"):
        wake_case["controller"].start_candidate(alias, publication, candidate_version="c2")
    next_owner = wake_case["controller"].start_candidate(
        shared, publication, candidate_version="c2"
    )
    assert current._retired and shared._runtime is next_owner
    assert shared.adaptation_snapshot().progress == paid
    assert shared.predict([0]).prediction == [0.95]
    assert gate.snapshot().admitted_updates == next_owner._budget.updates_completed == 2


def test_should_refuse_new_wrapper_after_original_owner_expires(case):
    import gc
    from weakref import ref

    original = ref(case.pop("shared"))
    gc.collect()
    assert original() is None
    case["shared"] = ResourceSharedRuntime(case["old"], case["gate"])
    with pytest.raises(ValueError, match="original sharing wrapper"):
        start(case)
    assert not case["old"]._retired


def change_on_final_snapshot(controller, monkeypatch, effect):
    def build(state):
        model = Native(state)
        snapshot = model.snapshot_state
        reads = 0

        def late_probe():
            nonlocal reads
            reads += 1
            if reads == 2:
                effect()
            return snapshot()

        monkeypatch.setattr(model, "snapshot_state", late_probe)
        return model

    controller._build = controller._evaluator._build = build


@pytest.mark.parametrize("lost_return", [False, True])
def test_should_keep_paid_decisions_when_final_snapshot_changes_progress(
    wake_case, lost_return, monkeypatch
):
    shared, controller = wake_case["shared"], wake_case["controller"]
    paid = shared.adaptation_snapshot().progress

    def reset():
        shared._action_progress = type(paid)()
        if lost_return:
            raise RuntimeError("lost snapshot")

    change_on_final_snapshot(controller, monkeypatch, reset)
    with pytest.raises(ValueError, match="changed original wake action progress"):
        start(wake_case)
    assert shared._runtime is wake_case["old"] and not wake_case["old"]._retired
    assert shared.adaptation_snapshot().progress == paid
    assert shared.predict([0]).prediction == [0.75]
    with pytest.raises(ValueError, match="attempt already consumed"):
        start(wake_case)


def test_should_refuse_initial_binding_after_publication():
    box = make_case(bind_before_publication=False)
    count = WORK["owners"]
    with pytest.raises(ValueError, match="original published owner"):
        start(box)
    assert WORK["owners"] == count and not box["old"]._retired


def test_should_bind_receipt_to_its_actual_runtime_even_with_a_shared_actor(case):
    owner = ActorShadowRuntime(
        case["source"],
        actor=case["actor"],
        actor_version="c0",
        candidate_version="c2",
        clock=LogicalClock(1),
        budget=ToyBudgetSession(ToyExecutionBudget(max_training_updates=2), lambda: 0.0),
        max_consolidations=0,
    )
    # A separate runtime can share the actor while owning an independent ledger.
    gate = ServingPriorityGate(SharingLimits(1, 2, 1), resource_available=lambda: True)
    other = ResourceSharedRuntime(owner, gate)
    gate.pause()
    with pytest.raises(ValueError, match="original published owner"):
        start(dict(case, shared=other))
    assert not owner._retired and not case["old"]._retired
    assert start(case) is case["shared"]._runtime


def test_should_refuse_decision_reset_in_initial_digest_before_builder(wake_case):
    shared = wake_case["shared"]
    controller = wake_case["controller"]
    paid = shared.adaptation_snapshot().progress
    before = WORK["owners"]

    def broken_digest(state):
        shared._action_progress = replace(paid, decisions_attempted=0)
        raise RuntimeError("lost digest")

    controller._digest = broken_digest
    with pytest.raises(ValueError, match="changed original wake action progress"):
        start(wake_case)
    assert WORK["owners"] == before and shared.adaptation_snapshot().progress == paid
    assert shared._runtime is wake_case["old"] and not wake_case["old"]._retired


def test_should_refuse_late_resource_changes_before_retiring_the_live_owner(case, monkeypatch):
    controller, gate = case["controller"], case["gate"]

    def defer():
        with gate.training() as reservation:
            assert reservation.reason == "paused"

    change_on_final_snapshot(controller, monkeypatch, defer)
    with pytest.raises(ValueError, match="sharing state changed"):
        start(case)
    assert case["shared"]._runtime is case["old"] and not case["old"]._retired
    assert gate.snapshot().admitted_updates == case["budget"].updates_completed == 1


def test_should_refuse_handoff_during_action_selection(wake_case):
    box = wake_case
    shared = box["shared"]
    owners = WORK["owners"]
    with shared._action_exclusive(), pytest.raises(ValueError, match="adaptation choice is busy"):
        start(box)
    assert shared._runtime is box["old"] and WORK["owners"] == owners
    assert start(box) is shared._runtime


def test_should_refuse_effects_outside_ordinary_wait_and_wake_before_builder():
    box = make_case(
        AdaptationEnvelope(
            (
                AdaptationAction("wake", 1),
                AdaptationAction("rate", 1, learning_rate_multiplier=2.0),
            ),
            3,
            2,
            max_learning_rate_multiplier=2.0,
        )
    )
    owners = WORK["owners"]
    with pytest.raises(ValueError, match="only its original wait and wake actions"):
        start(box)
    assert box["shared"]._runtime is box["old"] and WORK["owners"] == owners


def test_should_refuse_an_unsettled_action_history_before_builder(wake_case):
    box = wake_case
    shared = box["shared"]
    shared._action_progress = replace(shared._action_progress, unreturned_work_unknown=True)
    owners = WORK["owners"]
    with pytest.raises(ValueError, match="settled original wake action accounting"):
        start(box)
    assert shared._runtime is box["old"] and WORK["owners"] == owners


@pytest.mark.parametrize("lost_return", [False, True])
def test_should_preserve_paid_counters_and_old_owner_if_builder_alters_progress(
    wake_case, lost_return
):
    box = wake_case
    shared, controller = box["shared"], box["controller"]
    paid = shared.adaptation_snapshot().progress

    def corrupt(state):
        shared._action_progress = replace(paid, decisions_attempted=0)
        if lost_return:
            raise RuntimeError("lost builder return")
        return Native(state)

    controller._build = controller._evaluator._build = corrupt
    with pytest.raises(ValueError, match="changed original wake action progress"):
        start(box)
    assert shared.adaptation_snapshot().progress == paid
    assert shared._runtime is box["old"] and not box["old"]._retired
    assert shared.predict([0]).prediction == [0.75]
    with pytest.raises(ValueError, match="attempt already consumed"):
        start(box)


def test_should_capture_and_checkpoint_generation_offset_without_renumbering_prior_work(case):
    new = start(case)
    initial = new._inbox.capture_cursor()
    assert type(initial) is GenerationInboxCursor and initial.format_version == 3
    assert initial.completed_before_generation == initial.completed_updates == 1
    assert not initial.applied
    case["gate"].resume()
    queue(new, case["clock"], 1, 0.95)
    case["shared"].train_ready()
    case["gate"].pause()
    cursor = new._inbox.capture_cursor()
    assert cursor.applied[0].update_number == cursor.completed_updates == 2
    validate_inbox_cursor(cursor)
    control = CandidateCheckpointController(
        case["shared"],
        build_learner=Native,
        state_digest=digest,
        policy_digest=lambda m: digest("literal"),
    )
    token = control.capture()
    restored = control.restore(token)
    assert restored._inbox.capture_cursor() == cursor
    assert restored._inbox._generation_start_updates == 1
    assert restored._budget is case["budget"]


@pytest.mark.parametrize(
    "fault",
    [
        "copy",
        "receipt",
        "not_paused",
        "private",
        "pending",
        "stopped",
        "role",
        "managed",
        "action",
        "consent",
        "capacity",
        "version",
    ],
)
def test_should_refuse_unsupported_or_unpublished_state_before_builder(case, fault):
    receipt = case["receipt"]
    owner = case["old"]
    if fault == "copy":
        receipt = copy(receipt)
    elif fault == "receipt":
        object.__setattr__(receipt, "generation", 99)
    elif fault == "not_paused":
        case["gate"].resume()
    elif fault == "private":
        owner._candidate.state[0] = 0.9
    elif fault == "pending":
        owner.record_experience(
            Experience(
                "extra", "extra", 1, "a0", [0], "train", ExperiencePermissions(training=True)
            )
        )
    elif fault == "stopped":
        owner._stopped = True
    elif fault == "role":
        owner._training_role = "probe_train"
    elif fault == "managed":
        case["actor"]._payload_registry._lifecycle = object()
    elif fault == "action":
        case["shared"]._action_envelope = object()
    elif fault == "consent":
        owner._inbox._training_guard = lambda *a: True
    elif fault == "capacity":
        owner._inbox._capacity = 1
    elif fault == "version":
        owner._candidate_version = "changed"
    count = WORK["owners"]
    with pytest.raises(ValueError):
        case["controller"].start_candidate(case["shared"], receipt, candidate_version="c1")
    assert WORK["owners"] == count and not owner._retired
    assert case["shared"]._runtime is owner and case["budget"].updates_completed == 1


@pytest.mark.parametrize(
    "fault", ["budget", "clock", "receipt", "gate", "actor", "model", "builder_fail"]
)
def test_should_refuse_callback_changes_keep_old_owner_and_consume_failed_attempt(case, fault):
    controller = case["controller"]
    original = controller._build

    def build(state):
        model = original(state)
        if fault == "budget":
            case["budget"].budget = ToyExecutionBudget(max_training_updates=99)
        elif fault == "clock":
            case["old"]._inbox._clock = LogicalClock(1)
        elif fault == "receipt":
            object.__setattr__(
                next(iter(case["old"]._inbox._applied.values())), "sample_id", "changed"
            )
        elif fault == "gate":
            case["gate"]._admitted = 0
        elif fault == "actor":
            case["actor"]._slot.bundle.cache["changed"] = object()
        elif fault == "model":
            model.restore_state = lambda state: None
            model.state = [0.0, 0.0]
        else:
            raise RuntimeError("lost builder return")
        return model

    controller._build = controller._evaluator._build = build
    with pytest.raises((ValueError, RuntimeError)):
        start(case)
    assert case["shared"]._runtime is case["old"] and not case["old"]._retired
    assert case["budget"].updates_completed == 1
    count = WORK["owners"]
    with pytest.raises(ValueError, match="attempt already consumed"):
        start(case)
    assert WORK["owners"] == count


@pytest.mark.parametrize(
    "change",
    [
        {"format_version": 1},
        {"completed_before_generation": 0},
        {"completed_before_generation": True},
        {"completed_before_generation": 2},
        {"completed_updates": 2},
    ],
)
def test_should_refuse_false_generation_offsets_and_totals(change):
    cursor: GenerationInboxCursor = GenerationInboxCursor(
        3, "c1", 3, (), (), (), 1, False, 1, (), 1
    )
    with pytest.raises(ValueError):
        replace(cursor, **change)


def test_should_preserve_exact_default_cursor_fields_and_format(case):
    cursor = case["old"]._inbox.capture_cursor()
    assert type(cursor) is InboxCursor and cursor.format_version == 1
    assert "completed_before_generation" not in asdict(cursor)
    assert [f.name for f in fields(InboxCursor)] == [
        "format_version",
        "learner_version",
        "capacity",
        "experiences",
        "labels",
        "applied",
        "last_tick",
        "stopped",
        "completed_updates",
        "erased",
    ]


@pytest.mark.parametrize(
    "change", [{"update_number": 1}, {"learner_version": "c0"}, {"actor_version": "a0"}]
)
def test_should_refuse_generation_receipt_renumbering_or_relabeling(change):
    source = Experience("s1", "e1", 1, "c0", [0], "train", ExperiencePermissions(training=True))
    label = LabelArrival("l1", "s1", "e1", 1, "c0", [0.9])
    receipt = AppliedExperience(
        "s1", "e1", "l1", "c0", "c1", 1, 1, 1, 2, TrainingDiagnostic("literal", 0.0)
    )
    cursor: GenerationInboxCursor = GenerationInboxCursor(
        3, "c1", 3, (source,), (label,), (receipt,), 1, False, 2, (), 1
    )
    validate_inbox_cursor(cursor)
    with pytest.raises(ValueError):
        replace(cursor, applied=(replace(receipt, **change),))


def test_should_refuse_busy_actor_at_final_publication_without_partial_retirement(case):
    controller = case["controller"]
    original = controller._build
    # Existing actor lock is nonreentrant. Hold it only at final publication,
    # after ordinary state checks, by intercepting the nonblocking lease port.
    from contextlib import contextmanager

    @contextmanager
    def busy():
        with case["actor"]._read_gate:
            with PromotableActor._payload_exclusive(case["actor"]):
                yield

    case["actor"]._payload_exclusive = busy
    with pytest.raises(ValueError, match="busy"):
        start(case)
    assert not case["old"]._retired and case["shared"]._runtime is case["old"]
    assert controller._build is original

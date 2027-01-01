"""Probe the publication decision with literal ports and no learner or live resources."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any

import pytest

from src.app import candidate_checkpoint as checkpoint


@pytest.mark.parametrize(
    "wall,rss,refusal",
    [(10, 100, "wall"), (9, 101, "rss"), (9, 100, None)],
)
def test_last_prepared_policy_probe_counts_before_retirement(monkeypatch, wall, rss, refusal):
    # Only the final prepared policy probe consumes the remaining resource margin.
    observed = []
    probes = []
    restored: list[int] = []
    retired = []
    readings = (1, 50)

    def before_final():
        observed.append(readings)
        if readings[1] > 100:
            raise RuntimeError("rss")
        if readings[0] >= 10:
            raise RuntimeError("wall")

    def forbidden(*args):
        pytest.fail("handoff attempted training or prediction")

    @contextmanager
    def actor_read():
        # Publication must enter this non-reentrant region only after admission.
        assert refusal is None and observed[-1] == (wall, rss)
        yield

    def state_digest(value):
        assert value == 7
        probes.append("state")
        return "a" * 64

    def policy_digest(model):
        nonlocal readings
        assert model is staged
        probes.append("policy")
        if len(probes) == 5:
            readings = wall, rss
        return "b" * 64

    staged = SimpleNamespace(
        train_batch=forbidden,
        predict=forbidden,
        snapshot_state=lambda: 7,
        restore_state=restored.append,
    )
    actor = SimpleNamespace(
        _payload_registry=SimpleNamespace(_lifecycle=None),
        _owns=lambda model: False,
        _read_gate=actor_read(),
    )
    budget = SimpleNamespace(before_final=before_final, updates_completed=2)
    gate = SimpleNamespace(_checkpoint_lease=nullcontext, admitted_updates=3)
    prepared = SimpleNamespace(actor=actor, _budget=budget)
    owner = SimpleNamespace(
        actor=actor,
        _budget=budget,
        _exclusive=nullcontext,
        _owns_candidate=lambda model: False,
        _prepare_handoff=lambda model, inbox: prepared,
        _inbox=SimpleNamespace(_retire_ledger=lambda: retired.append("ledger")),
        _retired=False,
    )
    ticket: Any = object()
    pending = SimpleNamespace(
        owner=owner,
        budget=budget,
        view=SimpleNamespace(state=7, inbox=(), actor_version="first", actor_generation=0),
        native_digest="a" * 64,
        policy_digest="b" * 64,
    )
    original = (owner, gate, budget)
    shared = SimpleNamespace(_runtime=owner, _sharing=gate, _action_authority=original)
    controller: Any = SimpleNamespace(
        _shared=shared,
        _pending={ticket: pending},
        _exclusive=nullcontext,
        _check_current=lambda record: None,
        _attempts=0,
        _attempt_limit=1,
        _models=[],
        _build=lambda state: staged,
        _digest=state_digest,
        _policy=policy_digest,
        _require_shared_owner=lambda owner, gate, budget: None,
    )
    controller._require = controller._pending.__getitem__
    monkeypatch.setattr(checkpoint, "copy_graph", lambda producer, kind, state: state)
    monkeypatch.setattr(checkpoint, "_actor_stamp", lambda actor: ("first", 0))
    monkeypatch.setattr(checkpoint, "checkpoint_publication_lease", lambda *args: nullcontext())

    restore = checkpoint.CandidateCheckpointController.restore
    if refusal:
        with pytest.raises(RuntimeError, match=refusal):
            restore(controller, ticket)
        assert shared._runtime is owner and shared._action_authority is original
        assert not owner._retired and not retired
        assert controller._pending[ticket] is pending
    else:
        assert restore(controller, ticket) is prepared
        assert shared._runtime is prepared and owner._retired and retired == ["ledger"]
        assert not controller._pending
        runtime, retained_gate, retained_budget = shared._action_authority
        assert runtime is prepared and retained_gate is gate and retained_budget is budget

    assert probes == ["policy", "state", "policy", "state", "policy"]
    assert observed == [(1, 50), (1, 50), (wall, rss)]
    assert controller._attempts == 1 and controller._models == [staged] and restored == [7]
    assert shared._runtime.actor is actor and shared._runtime._budget is budget
    assert shared._sharing is gate and gate.admitted_updates == 3 and budget.updates_completed == 2

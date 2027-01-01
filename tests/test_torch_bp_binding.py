"""Inert optimizer references at the public snapshot and restore boundaries."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src.adapters import torch_array_weighted as weighted
from src.adapters import torch_feature_learner as native


class _Leaf:
    """An identity token that must never participate in a tensor comparison."""

    __hash__ = object.__hash__

    def __init__(self, shape=(2, 2)):
        self.shape = shape
        self.grad = None
        self.requires_grad = True

    def __eq__(self, other):
        pytest.fail("binding must not compare parameter values")

    def copy_(self, other):
        assert self.shape == other.shape

    def detach(self):
        return self


class _Head:
    feature_dim = num_classes = 2
    device = "cpu"

    def __init__(self):
        for name, shape in native._parameter_shapes(
            native.TorchFeaturePolicy("bp", 2, 2, 0)
        ).items():
            setattr(self, name, _Leaf(shape))


class _Optimizer:
    def __init__(self, head):
        self.param_groups = [dict(params=[getattr(head, name) for name in native._PARAMETERS])]
        self.state = {}

    def state_dict(self):
        pytest.fail("a stale reference reached ordinal serialization")


@pytest.fixture
def owner(monkeypatch):
    # No real tensor, optimizer, model initialization, fit or native runtime.
    monkeypatch.setattr(native, "BackpropMLPHead", _Head)
    monkeypatch.setattr(
        native, "require_torch", lambda: SimpleNamespace(device=str, no_grad=nullcontext)
    )
    head = _Head()
    learner = object.__new__(native.TorchFeatureLearner)
    learner._policy = native.TorchFeaturePolicy("bp", 2, 2, 0)
    learner._payload = (head, _Optimizer(head), 0, 0)
    return learner


@pytest.mark.parametrize("slots", [0, 2, 4])
def test_binding_observes_only_existing_owners_without_creating_slots(owner, slots):
    optimizer = owner._optimizer
    members = optimizer.param_groups[0]["params"]
    for leaf in members[:slots]:
        optimizer.state[leaf] = {}
    expected = tuple(id(p) for p in members)
    assert tuple(id(p) for p in native._bound_bp_parameters(owner._head, optimizer)) == expected
    assert [id(p) for p in optimizer.state] == list(expected[:slots])
    assert weighted._ownership(owner)[-1] == tuple((key, True, id(None)) for key in expected)


@pytest.mark.parametrize(
    "fault", ["peer", "reordered", "aliased", "width", "orphan", "missing", "extra", "group"]
)
def test_snapshot_refuses_stale_binding_before_gradients_or_serialization(owner, fault):
    original = owner._payload
    head, optimizer, _, _ = original
    members = optimizer.param_groups[0]["params"]
    if fault == "peer":
        members[0] = _Leaf(members[0].shape)
    elif fault == "reordered":
        members[0], members[2] = members[2], members[0]
    elif fault == "aliased":
        setattr(head, native._PARAMETERS[2], members[0])
        members[2] = members[0]
    elif fault == "width":
        setattr(head, native._PARAMETERS[0], _Leaf((2, 3)))
    elif fault == "orphan":
        optimizer.state[_Leaf()] = {"momentum_buffer": object()}
    elif fault == "missing":
        members.pop()
    elif fault == "extra":
        members.append(_Leaf())
    else:
        optimizer.param_groups.append(dict(params=[]))
    with pytest.raises(ValueError, match="optimizer .*binding changed"):
        owner.snapshot_state()
    with pytest.raises(ValueError, match="optimizer .*binding changed"):
        weighted._ownership(owner)
    assert owner._payload is original


def test_snapshot_rechecks_live_members_after_ordinal_serialization(owner, monkeypatch):
    payload = owner._payload
    optimizer = owner._optimizer
    foreign = _Leaf()

    def serialize():
        optimizer.param_groups[0]["params"][0] = foreign
        return {"param_groups": [{"params": [0, 1, 2, 3]}], "state": {}}

    monkeypatch.setattr(optimizer, "state_dict", serialize)
    monkeypatch.setattr(native, "TorchFeatureSnapshot", lambda *args: object())
    with pytest.raises(ValueError, match="optimizer binding changed"):
        owner.snapshot_state()
    assert optimizer.param_groups[0]["params"][0] is foreign
    assert owner._payload is payload


@pytest.mark.parametrize("fault", ["none", "replaced", "orphan"])
def test_restore_publishes_only_the_fresh_live_group_after_loading(owner, monkeypatch, fault):
    original = owner._payload
    head = _Head()
    staged = _Optimizer(head)
    snapshot = SimpleNamespace(
        policy=owner.policy,
        head_state={name: getattr(owner._head, name) for name in native._PARAMETERS},
        optimizer_state={"state": {}},
        gradients=None,
        completed_updates=0,
        training_examples=0,
    )

    def load(state):
        assert state == snapshot.optimizer_state and state is not snapshot.optimizer_state
        if fault == "replaced":
            staged.param_groups[0]["params"][0] = owner._head.weight_feature_hidden
        elif fault == "orphan":
            staged.state[owner._head.weight_feature_hidden] = {}

    monkeypatch.setattr(native, "_snapshot", lambda value: value)
    monkeypatch.setattr(native, "_components", lambda policy: (head, staged))
    monkeypatch.setattr(staged, "load_state_dict", load, raising=False)
    if fault == "none":
        owner.restore_state(snapshot)
        assert owner._head is head and owner._optimizer is staged
        assert all(
            p is getattr(head, name) and p is not getattr(original[0], name)
            for p, name in zip(staged.param_groups[0]["params"], native._PARAMETERS, strict=True)
        )
    else:
        with pytest.raises(ValueError, match="optimizer .*binding changed"):
            owner.restore_state(snapshot)
        assert owner._payload is original

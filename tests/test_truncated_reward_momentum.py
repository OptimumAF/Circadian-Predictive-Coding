"""Prospective CPU-only software fixture for #932. Requires separate admission."""

from collections import Counter
from dataclasses import replace
import math
import os
from struct import pack
from typing import Any

import pytest

from src.adapters import torch_recurrent_learner as native
from src.adapters import torch_recurrent_reward as full
from src.adapters import torch_recurrent_truncated_reward as cut
from src.core.demonstration_episode import DemonstrationTransition
from src.core.policy_gradient_episode import PolicyGradientEpisode

NAMES = ("weight_input", "weight_recurrent", "bias_hidden", "weight_output", "bias_output")
INITIAL = (0.5, 0.5, 0.125, 0.5, -0.5, 1 / 32, -1 / 32)
PRIOR = (1, -2, 3, 4, -4, 5, -5)
Snapshot = native.TorchRecurrentSnapshot


class LateFault(Exception):
    """Refuse only after real staged validation and before publication."""


def packet(probabilities: tuple[tuple[float, ...], ...]) -> PolicyGradientEpisode:
    rows = (
        DemonstrationTransition(0, (0.5,), 0, 0.0, (-0.25,), False, 2),
        DemonstrationTransition(1, (-0.25,), 1, 0.0, (0.75,), False, 2),
        DemonstrationTransition(2, (0.75,), 0, 0.5, (0.0,), True, 2),
    )
    return PolicyGradientEpisode(
        "literal-932-momentum", "synthetic", "train", rows, probabilities, "terminal", 2
    )


def close(actual: float, expected: float) -> None:
    assert math.isfinite(actual) and math.isfinite(expected)
    assert math.isclose(actual, expected, abs_tol=2e-6, rel_tol=2e-5)


def cells(state: Snapshot) -> tuple[tuple[float, ...], ...]:
    velocity = {
        key: state.optimizer_state["state"][i]["momentum_buffer"] for i, key in enumerate(NAMES)
    }

    def values(blocks: dict[str, Any]) -> tuple[float, ...]:
        return tuple(value for key in NAMES for value in blocks[key].tolist()[0])

    return values(state.gradients), values(velocity), values(state.parameters)


def same(left: Snapshot, right: Snapshot) -> None:
    assert left.format_version == right.format_version == 1
    assert left.policy == right.policy
    assert left.completed_updates == right.completed_updates
    assert left.training_examples == right.training_examples
    assert left.optimizer_state["param_groups"] == right.optimizer_state["param_groups"]
    for a, b in zip(cells(left), cells(right), strict=True):
        assert pack("<7f", *a) == pack("<7f", *b)


def compare(state: Snapshot, reference: Any) -> None:
    assert (state.completed_updates, state.training_examples) == (2, 6)
    expected = reference.gradients, reference.velocity, reference.parameters
    for actual, goal in zip(cells(state), expected, strict=True):
        for value, target in zip(actual, goal, strict=True):
            close(value, target)


class Trace:
    """One nonrenewable arm. Debit before entering each observed operation."""

    def __init__(self, name: str, split: bool):
        self.name = name
        self.widths = (2, 1) if split else (3,)
        self.limits = dict(
            owner=1,
            randn=3,
            zeros=2,
            literal=15,
            restore_state=1,
            snapshot_state=4,
            _restore=2,
            _snapshot=8,
            _capture=6,
            _optimizer=3,
            request=1,
            policy_gradient_weights=1,
            _reward_loss=int(not split),
            _windowed_forward=int(split),
            _loss_from_logits=int(split),
            _forward=len(self.widths),
            rows=3,
            _probabilities=1,
            zero_grad=1,
            backward=1,
            step=1,
        )
        self.used: Counter[str] = Counter()
        self.carry = 0.0
        self.logits: list[list[float]] = []
        self.staged: Snapshot | None = None

    def debit(self, key: str, amount: int = 1) -> None:
        self.used[key] += amount
        print(self.name, key, self.used[key], flush=True)
        assert 0 < self.used[key] <= self.limits[key]

    def observe(self, patch: pytest.MonkeyPatch, owner: Any, key: str) -> None:
        original = getattr(owner, key)

        def checked(*args: Any, **kwargs: Any) -> Any:
            self.debit(key)
            if key == "_forward":
                _, inputs, hidden = args
                width = self.widths[self.used[key] - 1]
                assert len(inputs) == width
                assert not hidden.requires_grad and hidden.item() == self.carry
                self.debit("rows", width)
            result = original(*args, **kwargs)
            if key == "_restore" and owner is not native:
                # Observe only the staged instance, leaving Torch's class hooks intact.
                _, optimizer = result
                self.observe(patch, optimizer, "zero_grad")
                self.observe(patch, optimizer, "step")
            elif key in ("_reward_loss", "_loss_from_logits"):
                self.observe(patch, result, "backward")
            elif key == "_forward":
                scores, end = result
                assert end.requires_grad
                self.carry = end.item()
                self.logits.extend(scores.tolist())
            elif key == "policy_gradient_weights":
                assert result == (1 / 8,) * 3
            elif key == "_capture" and owner is not native:
                self.staged = result
                if self.name == "fault":
                    raise LateFault
            return result

        patch.setattr(owner, key, checked)

    def install(self, patch: pytest.MonkeyPatch) -> None:
        # Why this: the two adapters bind aliases at import. A covering call
        # delegates into the original module, whose forward has its own binding.
        for owner in (native, full, cut):
            for key in ("_snapshot", "_capture", "_restore"):
                self.observe(patch, owner, key)
        for owner in (full, cut):
            for key in ("_forward", "_probabilities", "_reward_loss", "policy_gradient_weights"):
                self.observe(patch, owner, key)
        for key in ("_windowed_forward", "_loss_from_logits"):
            self.observe(patch, cut, key)
        self.observe(patch, native, "_optimizer")
        self.observe(patch, native.TorchRecurrentLearner, "snapshot_state")
        self.observe(patch, native.TorchRecurrentLearner, "restore_state")


def checkpoint(torch: Any, cold: Snapshot, trace: Trace) -> Snapshot:
    def blocks(values: tuple[float, ...]) -> dict[str, Any]:
        rows = (values[:1], values[1:2], values[2:3], values[3:5], values[5:])
        result = {}
        for name, row in zip(NAMES, rows, strict=True):
            trace.debit("literal")
            result[name] = torch.tensor([row], dtype=torch.float32, device="cpu")
        return result

    buffers = blocks(tuple(v / 64 for v in PRIOR))
    state = {i: {"momentum_buffer": buffers[key]} for i, key in enumerate(NAMES)}
    return replace(
        cold,
        parameters=blocks(INITIAL),
        gradients=blocks(tuple(v / 32 for v in PRIOR)),
        optimizer_state={"state": state, "param_groups": cold.optimizer_state["param_groups"]},
        completed_updates=1,
        training_examples=3,
    )


def exercise(
    torch: Any, episode: PolicyGradientEpisode, trace: Trace, span: int, expected: Any
) -> tuple[Snapshot, float | None]:
    policy = native.TorchRecurrentPolicy(1, 1, 2, 28, 1 / 8, 1 / 2, 3)
    trace.debit("owner")
    # Charge the pinned constructor's entire initialization before entry.
    # A failure spends all five blocks, even if only a prefix was attempted.
    trace.debit("randn", 3)
    trace.debit("zeros", 2)
    learner = native.TorchRecurrentLearner(policy)
    initial = checkpoint(torch, learner.snapshot_state(), trace)
    learner.restore_state(initial)
    behavior = learner.snapshot_state()
    same(behavior, initial)
    payload = learner._payload
    trace.debit("request")
    loss: float | None
    try:
        if span == 0:
            diagnostic = learner.train_reward_episode(episode, behavior, discount=0.5)
            assert diagnostic.definition == full.TORCH_RECURRENT_REWARD_ID
        else:
            diagnostic = cut.train_truncated_reward_episode(
                learner, episode, behavior, unroll=span, discount=0.5
            )
            assert diagnostic.definition == cut.TORCH_RECURRENT_TRUNCATED_REWARD_ID
    except LateFault:
        assert trace.name == "fault" and learner._payload is payload
        same(learner.snapshot_state(), initial)
        loss = None
    else:
        assert trace.name != "fault" and learner._payload is not payload
        loss = diagnostic.value
        close(loss, expected.loss)
        assert trace.staged is not None
        same(learner.snapshot_state(), trace.staged)
    same(behavior, initial)
    assert trace.used == Counter(trace.limits)
    assert trace.staged is not None and trace.staged.policy == policy
    assert trace.staged.optimizer_state["param_groups"] == initial.optimizer_state["param_groups"]
    compare(trace.staged, expected)
    print(trace.name, loss, trace.logits, cells(trace.staged), flush=True)
    return trace.staged, loss


@pytest.mark.prospective_native
def test_single_update_momentum(torch):
    """Stop at the first discrepancy. No native component runs during collection."""
    from truncated_reward_oracle import oracle

    if os.environ.get("CIRCADIAN_932_ADMISSION") != "single-cpu-child-932" or not __debug__:
        pytest.fail("requires a separately admitted #932 child with active assertions")
    assert torch.get_num_threads() == 1
    assert torch.get_default_dtype() == torch.float32
    print("oracle full", flush=True)
    intact = oracle(())
    print("oracle cut", flush=True)
    detached = oracle((2,))
    assert intact.probabilities == detached.probabilities
    assert intact.loss == detached.loss
    assert abs(intact.gradients[1] - detached.gradients[1]) > 1e-5
    episode = packet(intact.probabilities)
    states: dict[str, Snapshot] = {}
    original: list[list[float]] = []
    losses = []
    for name, span in (("legacy", 0), ("cover", 3), ("cut", 2), ("fault", 2)):
        trace = Trace(name, span == 2)
        with pytest.MonkeyPatch.context() as patch:
            trace.install(patch)
            state, loss = exercise(torch, episode, trace, span, detached if span == 2 else intact)
        states[name] = state
        if name == "legacy":
            original = trace.logits
        if loss is not None:
            losses.append(pack("<f", loss))
            assert losses[-1] == losses[0]
        for row, baseline in zip(trace.logits, original, strict=True):
            assert pack("<2f", *row) == pack("<2f", *baseline)
        if name == "cover":
            same(states["legacy"], state)
        elif name == "cut":
            uncut, truncated = cells(states["legacy"])[0], cells(state)[0]
            assert abs(uncut[1] - truncated[1]) > 1e-5
            for i in range(3, 7):
                close(uncut[i], truncated[i])
        elif name == "fault":
            same(states["cut"], state)
    print("932 complete: 4 paid steps, 3 commits, 1 late refusal", flush=True)

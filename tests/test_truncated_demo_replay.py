"""Invented three-row wires and inert ports. No framework, learning or environment."""

from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.core.demonstration_episode import (
    DemonstrationEpisode,
    DemonstrationTransition,
    EpisodeReplaySchema,
    encode_episode,
)
from src.core.learner_ports import TrainingUpdateFailed


demo = import_module("src.adapters.torch_recurrent_demo_replay")
windows = import_module("src.adapters.torch_recurrent_truncated_reward")


class ShortBudget(Exception):
    pass


class Budget:
    def __init__(self, log):
        self.log = log
        self.remaining_replay_examples = 3
        self.replay_examples_completed = 0

    def before_sleep(self):
        self.log.append("budget")

    def before_final(self):
        self.log.append("final budget")

    def stop_replay(self):
        raise ShortBudget

    def record_replay(self, rows):
        self.log.append(("charge", rows))
        self.replay_examples_completed += rows
        self.remaining_replay_examples -= rows


class Owner:
    def __init__(self, log):
        self.log = log
        self.policy = SimpleNamespace(
            feature_dim=1, hidden_dim=1, num_classes=2, max_episode_steps=3
        )
        self.live = object()
        self.saved = SimpleNamespace(policy=self.policy, completed_updates=2, training_examples=5)

    def snapshot_state(self):
        self.log.append("snapshot")
        return self.saved

    @property
    def _payload(self):
        return self.live

    @_payload.setter
    def _payload(self, value):
        self.log.append("publish")
        self.live = value


class Carry:
    def __init__(self, log, position=0, detached=False):
        self.log = log
        self.position = position
        self.detached = detached

    def detach(self):
        self.log.append(("cut", self.position))
        return Carry(self.log, self.position, True)


@pytest.fixture
def ports(monkeypatch):
    points = ((0.25,), (-0.5,), (0.75,), (0.0,))
    expected = DemonstrationEpisode(
        "literal",
        "toy",
        "train",
        tuple(
            DemonstrationTransition(i, points[i], action, 0.0, points[i + 1], i == 2)
            for i, action in enumerate((1, 0, 1))
        ),
    )
    schema = EpisodeReplaySchema(1, 3)
    wire, dummy = encode_episode(expected, schema)
    log: list[object] = []
    owner, budget = Owner(log), Budget(log)
    old = owner.live
    params = object()
    native, opt, loss = Mock(), Mock(), Mock()
    error = RuntimeError("scripted refusal")
    state = SimpleNamespace(fail=None)

    def record(name):
        log.append(name)
        if name == state.fail:
            raise error

    def restore(saved):
        assert saved is owner.saved
        record("restore")
        return params, opt

    def reset(*args, **kwargs):
        record("reset")
        return Carry(log)

    def forward(parameters, rows, hidden):
        assert parameters is params
        batch = tuple(float(row[0]) for row in rows)
        log.append(("slice", batch, hidden.position, hidden.detached))
        if state.fail == "second" and hidden.position:
            raise error
        return batch, Carry(log, hidden.position + len(batch))

    def join(chunks, dim):
        assert dim == 0
        record("join")
        return tuple(item for chunk in chunks for item in chunk)

    def ce(logits, labels, *, reduction):
        log.append(("ce", logits, labels, reduction))
        return loss

    def capture(*args):
        assert args == (params, opt, owner.policy, 3, 8)
        record("capture")

    native.zeros.side_effect = reset
    native.cat.side_effect = join
    native.from_numpy.side_effect = lambda array: tuple(array.tolist())
    native.nn.functional.cross_entropy.side_effect = ce
    opt.zero_grad.side_effect = lambda **kwargs: record("zero")
    loss.item.return_value = 0.25
    loss.backward.side_effect = lambda: record("backward")
    opt.step.side_effect = lambda: record("step")
    for module in (demo, windows):
        monkeypatch.setattr(module, "require_torch", lambda: native)
        monkeypatch.setattr(module, "_forward", forward)
    monkeypatch.setattr(demo, "TorchRecurrentLearner", Owner)
    monkeypatch.setattr(demo, "ToyBudgetSession", Budget)
    monkeypatch.setattr(demo, "_features", lambda values, policy: values)
    monkeypatch.setattr(demo, "_restore", restore)
    same = Mock(side_effect=lambda a, b: a is b is owner.saved)
    decode = Mock(wraps=demo.decode_episode)
    monkeypatch.setattr(demo, "_same_snapshot", same)
    monkeypatch.setattr(demo, "decode_episode", decode)
    monkeypatch.setattr(demo, "_capture", capture)

    def invoke(unroll, **changes):
        options = dict(
            expected=expected,
            expected_episode_id="literal",
            expected_context="toy",
            unroll=unroll,
            replay_budget=budget,
        )
        options.update(changes)
        return demo.train_truncated_replay_episode(owner, wire, dummy, schema, **options)

    return SimpleNamespace(
        invoke=invoke,
        same=same,
        decode=decode,
        owner=owner,
        old=old,
        budget=budget,
        expected=expected,
        dummy=dummy,
        log=log,
        state=state,
        error=error,
        params=params,
        opt=opt,
        native=native,
    )


START = ["budget", ("charge", 3), "snapshot", "restore", "zero", "reset"]
MEAN = ("ce", (0.25, -0.5, 0.75), (1, 0, 1), "mean")
TWO = [("slice", (0.25, -0.5), 0, False), ("cut", 2), ("slice", (0.75,), 2, True)]
FULL = [("slice", (0.25, -0.5, 0.75), 0, False)]


@pytest.mark.parametrize(
    "span,body",
    [
        (
            1,
            [
                ("slice", (0.25,), 0, False),
                ("cut", 1),
                ("slice", (-0.5,), 1, True),
                ("cut", 2),
                ("slice", (0.75,), 2, True),
                "join",
            ],
        ),
        (2, [*TWO, "join"]),
        (3, FULL),
        (4, FULL),
    ],
)
def test_one_presentation_one_mean_and_one_publication(ports, span, body):
    result = ports.invoke(span)
    assert result.definition == demo.TORCH_RECURRENT_TRUNCATED_REPLAY_CE_ID
    assert result.value == 0.25
    assert ports.decode.call_count == 2
    ports.same.assert_called_once_with(ports.owner.saved, ports.owner.saved)
    assert ports.log == [
        *START,
        *body,
        MEAN,
        "backward",
        "step",
        "capture",
        "budget",
        "snapshot",
        "final budget",
        "publish",
    ]
    ports.opt.zero_grad.assert_called_once_with(set_to_none=True)
    ports.native.zeros.assert_called_once_with((1, 1), dtype=ports.native.float32, device="cpu")
    assert ports.budget.replay_examples_completed == 3
    assert ports.owner.live == (ports.params, ports.opt, 3, 8)


@pytest.mark.parametrize(
    "case", ["id", "context", "role", "target", "dummy", "span", "policy", "unbounded", "short"]
)
def test_refuse_before_debit_and_staging(ports, case):
    options = {}
    episode = ports.expected
    if case == "id":
        options["expected_episode_id"] = "other"
    elif case == "context":
        options["expected_context"] = "other"
    elif case == "role":
        options["expected"] = replace(episode, role="probe_train")
    elif case == "target":
        first, *rest = episode.transitions
        options["expected"] = replace(episode, transitions=(replace(first, action=0), *rest))
    elif case == "dummy":
        ports.dummy[0, 0] = 1.0
    elif case == "policy":
        ports.owner.policy.num_classes = 3
    elif case == "unbounded":
        ports.budget.remaining_replay_examples = None
    elif case == "short":
        ports.budget.remaining_replay_examples = 2

    with pytest.raises(ShortBudget if case == "short" else ValueError):
        ports.invoke(True if case == "span" else 2, **options)
    assert ports.log == (["budget"] if case in ("unbounded", "short") else [])
    assert ports.decode.call_count == int(case not in ("id", "context", "role", "span"))
    assert ports.budget.replay_examples_completed == 0
    assert ports.owner.live is ports.old


@pytest.mark.parametrize(
    "failed,span,stage,attempts",
    [
        ("second", 2, "forward", TWO),
        ("backward", 3, "backward", [*FULL, MEAN, "backward"]),
        ("capture", 2, "capture", [*TWO, "join", MEAN, "backward", "step", "capture"]),
    ],
)
def test_paid_prefix_is_preserved_without_publication_or_retry(
    ports, failed, span, stage, attempts
):
    ports.state.fail = failed
    with pytest.raises(TrainingUpdateFailed) as caught:
        ports.invoke(span)
    assert ports.log == [*START, *attempts]
    assert caught.value.__cause__ is ports.error
    assert ports.decode.call_count == 1
    ports.same.assert_not_called()
    assert ports.owner.live is ports.old and ports.budget.replay_examples_completed == 3
    assert caught.value.definition == demo.TORCH_RECURRENT_TRUNCATED_REPLAY_CE_ID
    work = caught.value.work
    assert work["rows_charged"] == 3 and work["published"] is False
    assert work["windows_planned"] == (2 if span == 2 else 1)
    assert work["cuts_planned"] == (1 if span == 2 else 0)
    stages = ("snapshot", "restore", "forward", "loss", "backward", "step", "capture", "recheck")
    stop = stages.index(stage)
    for index, name in enumerate(stages):
        assert work[f"{name}_attempted"] == int(index <= stop)
        assert work[f"{name}_returned"] == int(index < stop)

"""Exercise paid dispatch through inert ports. Never train or calculate a metric."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from src.adapters import stream_rehearsal_pilot as pilot
from src.app import coupled_attribution as app


@dataclass(frozen=True)
class Receipt:
    index: int


class Ports:
    def __init__(self, monkeypatch, failure):
        self.failure = failure
        self.log: list[str] = []
        self.calls: Any = None
        self.token = object()
        self.target = object()
        self.batch = SimpleNamespace(
            features=self, targets=self.target, num_classes=2, context="old"
        )
        self.source = SimpleNamespace(fork=self.fork, snapshot_state=self.source_snapshot)
        monkeypatch.setattr(app, "_probability_scores", self.metric)
        monkeypatch.setattr(app, "_categorical_scores", self.unexpected)

    @staticmethod
    def unexpected(*args):
        raise AssertionError("unexpected categorical port")

    def __len__(self):
        return 1

    def copy(self):
        self.log.append("copy")
        if self.failure == "copy":
            raise RuntimeError("copy")
        return (self.token,)

    def fork(self):
        self.log.append("fork")
        return self

    def restore_state(self, state):
        assert state == "fixed"
        self.log.append("restore")

    def snapshot_state(self):
        self.log.append("verify")
        return "fixed"

    def source_snapshot(self):
        self.log.append("source")
        if self.failure == "drift" and self.log.count("source") == 2:
            return "changed"
        return "fixed"

    @property
    def predict(self):
        self.log.append("resolve")
        if self.failure == "resolve":
            raise RuntimeError("resolve")
        return self.dispatch

    def dispatch(self, inputs):
        assert inputs == (self.token,)
        self.log.append("predict")
        n = self.log.count("predict")
        if self.calls is not None:
            assert (self.calls.attempted, self.calls.returned) == (n, n - 1)
        if n == 2 and self.failure == "dispatch":
            raise RuntimeError("dispatch")
        return self.token

    def metric(self, answer, target):
        assert answer is self.token and target is self.target
        self.log.append("metric")
        if self.log.count("metric") == 2 and self.failure == "metric":
            raise RuntimeError("metric")
        return None

    def before_final(self):
        previous = self.log[-1] if self.log else None
        self.log.append("guard")
        if previous == "predict" and self.calls is not None:
            assert self.calls.returned == self.log.count("predict")
        if self.log.count("predict") == 2:
            if self.failure == "guard" and previous == "predict":
                raise RuntimeError("guard")
            if self.failure == "finish" and previous == "metric":
                raise RuntimeError("finish")

    def outcomes(self, result):
        self.log.append("outcome")
        if self.failure == "outcome":
            raise RuntimeError("outcome")
        return None


def run_arm(monkeypatch, ports):
    # Replace owners, wake work and numerical ports. Keep the actual wrapper, finish,
    # scorer and post-result ownership checks in their production order.
    finish = app.AttributionStream.finish

    def prepared(source, training, heldout, *, budget, **options):
        def ready(n, *, wake_calls):
            assert n == 1 and type(wake_calls) is app.WakeCalls and wake_calls.attempted == 0
            ports.log.append("ready")

        shell: Any = SimpleNamespace(
            _exclusive=nullcontext,
            _require_open=lambda: None,
            _check_original=lambda: ports.log.append("original"),
            _completed=1,
            _next_tick=3,
            _delay=2,
            _training=training,
            _heldout=heldout,
            _runtime=SimpleNamespace(applied_updates=(Receipt(1),)),
            _states=[(1, "fixed")],
            _checkpoints=(1,),
            _training_only=False,
            _learner=source,
            _budget=budget,
            _training_role="train",
            _original_feature_observer=None,
            _rehearsal=None,
            _renewal=None,
            _capacity=None,
            run_until=ready,
        )

        def seal(*, score_calls):
            ports.calls = score_calls
            return finish(shell, score_calls=score_calls)

        shell.finish = seal
        return shell

    budget = SimpleNamespace(
        attach_memory=lambda _: None, before_final=ports.before_final, updates_completed=0
    )
    monkeypatch.setattr(app, "AttributionStream", prepared)
    monkeypatch.setattr(pilot, "monotonic", lambda: 0.0)
    monkeypatch.setattr(pilot, "ToyBudgetSession", lambda *args: budget)
    monkeypatch.setattr(pilot, "pickle", SimpleNamespace(dumps=lambda value: value))
    monkeypatch.setattr(pilot, "build_learner", lambda *args: ports.source)
    monkeypatch.setattr(
        pilot,
        "build_stream",
        lambda *args: (
            (SimpleNamespace(features=(None,), context="new", num_classes=2),),
            (ports.batch, SimpleNamespace(**{**vars(ports.batch), "context": "new"})),
        ),
    )
    monkeypatch.setattr(pilot, "_outcomes", ports.outcomes)
    row = dict(method="literal", status="not_run")
    pilot._run_one(row, None, 1.0, None, no_replay=True)
    return row


@pytest.mark.parametrize(
    "failure,attempted,returned,metrics",
    [
        (None, 2, 2, 2),
        ("resolve", 0, 0, 0),
        ("copy", 0, 0, 0),
        ("dispatch", 2, 1, 1),
        ("guard", 2, 2, 1),
        ("metric", 2, 2, 2),
        ("finish", 2, 2, 2),
        ("drift", 2, 2, 2),
        ("outcome", 2, 2, 2),
    ],
)
def test_arm_keeps_only_paid_counts_on_loss(monkeypatch, failure, attempted, returned, metrics):
    ports = Ports(monkeypatch, failure)
    row = run_arm(monkeypatch, ports)
    assert ports.log.count("predict") == attempted
    assert ports.log.count("metric") == metrics
    assert asdict(ports.calls) == dict(attempted=attempted, returned=returned)
    assert "verify" not in ports.log
    complete = dict(
        status="complete",
        rehearsal=None,
        wake_updates=0,
        replay_charged_examples=0,
        stream_result=dict(score_forward_calls=1),
    )
    total = pilot._paired_totals([complete, row])
    assert total["known_completed_score_forwards"] == 1 + returned
    if failure is None:
        first = ports.log.index("resolve")
        assert ports.log[first : first + 5] == ["resolve", "copy", "predict", "guard", "metric"]
        assert row["status"] == "complete" and "failed_score_calls" not in row
        assert row["stream_result"]["score_forward_calls"] == 2
        assert total["final_score_forwards"] == 3
        return
    assert row["status"] == "failed"
    reason = "rehearsal changed the source learner" if failure == "drift" else failure
    assert row["reason"] == f"RuntimeError: {reason}"
    assert "stream_result" not in row and "outcomes" not in row
    assert total["final_score_forwards"] is None and total["native_train_calls"] is None
    if attempted:
        assert row["failed_score_calls"] == dict(attempted=attempted, returned=returned)
    else:
        assert "failed_score_calls" not in row


@pytest.mark.parametrize("progress_enabled", [False, True])
def test_existing_verified_and_progress_orders_remain_distinct(monkeypatch, progress_enabled):
    ports: Any = Ports(monkeypatch, None)
    progress: dict[str, Any] | None = {} if progress_enabled else None
    app._score_checkpoints(
        ports.source,
        [(0, "fixed")],
        (),
        (ports.batch,),
        ports,
        verify_state=True,
        score_progress=progress,
    )
    prefix = [
        "guard",
        "fork",
        "guard",
        "guard",
        "restore",
        "guard",
        "verify",
        "guard",
        "verify",
        "resolve",
        "copy",
        "predict",
    ]
    if progress is not None:
        assert ports.log == [*prefix, "metric", "guard", "verify"]
        assert progress["status"] == "complete"
        assert progress["prediction_calls_attempted"] == progress["prediction_calls_completed"] == 1
    else:
        assert ports.log == [*prefix, "guard", "verify", "metric", "guard"]


def test_refuse_overlapping_counters_before_any_work(monkeypatch):
    ports: Any = Ports(monkeypatch, None)
    calls = app.ScoreCalls()
    progress: dict[str, Any] = {}
    with pytest.raises(ValueError):
        app._score_checkpoints(
            ports.source,
            [(0, "fixed")],
            (),
            (ports.batch,),
            ports,
            score_progress=progress,
            score_calls=calls,
        )
    assert ports.log == [] and progress == {}
    assert (calls.attempted, calls.returned) == (0, 0)

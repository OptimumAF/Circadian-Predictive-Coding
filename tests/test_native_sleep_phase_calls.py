"""Exercise the native sleep dispatcher with inert ports and an integer clock script."""

from types import SimpleNamespace
from typing import Any

import pytest

from src.core import circadian_predictive_coding as native
from src.core.sleep_phase_timing import SleepPhaseTiming

_Native = native.CircadianPredictiveCodingNetwork
_STAGES = ("split", "prune", "homeostasis", "replay")


class _Script:
    """Expose routing operands and one reversible scalar without constructing a network."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, fail: str = "") -> None:
        monkeypatch.setattr(native, "perf_counter", lambda: 0.0)
        self.trace: list[str] = []
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.dispatch: dict[str, Any] = {}
        self.error = RuntimeError("stub fault")
        self.fail = fail
        self.timer = SleepPhaseTiming(clock=self.tick)
        self.policy: Any = object()  # Opaque identity passed straight to the proposal stub.
        self.snapshots = [SimpleNamespace(input_batch=SimpleNamespace(shape=(2, 0)))]
        self.telemetry: dict[str, Any] = {}
        self.stub: Any = SimpleNamespace(
            config=SimpleNamespace(
                sleep_mode="components",
                sleep_enable_split=True,
                sleep_enable_prune=True,
                sleep_enable_homeostasis=True,
                sleep_enable_replay=True,
                sleep_enable_chemical_reset=False,
            ),
            hidden_dim=2,
            _epochs_since_sleep=3,
            _sleep_events=0,
            _resolve_sleep_budgets=lambda **_: (1, 1, False),
            _chemical_summaries=lambda: None,
            snapshot_state=self.snapshot,
            restore_state=self.restore,
            _execute_sleep_event=self.execute,
            _planned_replay_snapshots=lambda: self.snapshots,
            _derive_indices_from_policy=self.proposals,
            get_neuron_lineage=lambda: SimpleNamespace(
                neuron_ids=tuple(range(self.stub.hidden_dim))
            ),
            get_pending_prune_ids=lambda: (0,),
            _split_neurons=self.split,
            _schedule_or_prune=lambda indices: self.record("prune", indices),
            _apply_homeostatic_downscaling=lambda: self.record("homeostasis"),
            _run_replay_consolidation=self.replay,
            _reset_history_if_width_changed=lambda old: self.trace.append("reset"),
            _validate_sleep_post_state=lambda: self.trace.append("post"),
            _executed_sleep_telemetry=self.telemetry.update,
            _skipped_sleep_result=lambda **kwargs: kwargs["reason"],
        )

    def snapshot(self) -> int:
        self.trace.append("snapshot")
        return int(self.stub.hidden_dim)

    def restore(self, width: int) -> None:
        self.trace.append("restore")
        self.stub.hidden_dim = width

    def execute(self, **kwargs: Any) -> native.SleepEventResult:
        self.dispatch = kwargs
        return _Native._execute_sleep_event(self.stub, **kwargs)

    def proposals(
        self, policy: object, *, split_budget: int, prune_budget: int
    ) -> tuple[tuple[int], tuple[int]]:
        assert policy is self.policy and (split_budget, prune_budget) == (1, 1)
        return (1,), (0,)

    def tick(self) -> int:
        self.trace.append("tick")
        return 3 * len(self.trace)

    def record(self, stage: str, *args: object) -> None:
        self.trace.append(stage)
        self.calls.append((stage, args))
        if stage == self.fail:
            raise self.error

    def split(self, indices: tuple[int, ...]) -> None:
        self.record("split", indices)
        self.stub.hidden_dim += len(indices)

    def replay(self, *args: object) -> tuple[int, int]:
        self.record("replay", *args)
        return 2, 1

    def run(self, **kwargs: Any) -> Any:
        return _Native.sleep_event(self.stub, self.policy, **kwargs)


@pytest.mark.parametrize("bounded", [False, True])
def test_native_timer_preserves_operands_and_return(
    monkeypatch: pytest.MonkeyPatch, bounded: bool
) -> None:
    script = _Script(monkeypatch)
    options = {"max_replay_examples": 2} if bounded else {}
    plain = script.run(**options)
    assert "phase_timing" not in script.dispatch
    assert script.trace == ["snapshot", *_STAGES, "reset", "post"]
    plain_facts = script.telemetry.copy()
    plain_calls = script.calls.copy()
    script.trace.clear()
    script.calls.clear()
    script.telemetry.clear()
    script.stub.hidden_dim = 2
    observed = script.run(phase_timing=script.timer, **options)
    assert observed == plain
    assert script.dispatch["phase_timing"] is script.timer
    assert script.telemetry == plain_facts
    assert script.telemetry["split_pairs"] == ((1, 2),)
    assert script.telemetry["scheduled_prune_ids"] == (0,)
    assert (script.telemetry["replay_examples"], script.telemetry["replay_updates"]) == (2, 1)
    assert (
        script.calls
        == plain_calls
        == [
            ("split", ((1,),)),
            ("prune", ((0,),)),
            ("homeostasis", ()),
            ("replay", (script.snapshots,) if bounded else ()),
        ]
    )
    if bounded:
        assert script.calls[-1][1][0] is script.snapshots
    brackets = [entry for stage in _STAGES for entry in ("tick", stage, "tick")]
    assert script.trace == ["snapshot", *brackets, "reset", "post"]
    assert script.timer.snapshot() == [
        {"stage": stage, "elapsed_ns": 6, "raised": False} for stage in _STAGES
    ]


def test_empty_structural_operands_are_reached(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _Script(monkeypatch)
    config = script.stub.config
    config.sleep_enable_split = config.sleep_enable_prune = False
    config.sleep_enable_homeostasis = config.sleep_enable_replay = False
    event = script.run(phase_timing=script.timer, max_replay_examples=0)
    assert event.performed
    assert script.calls == [("split", ((),)), ("prune", ((),))]
    assert [row["stage"] for row in script.timer.snapshot()] == ["split", "prune"]
    assert (script.telemetry["replay_examples"], script.telemetry["replay_updates"]) == (0, 0)


@pytest.mark.parametrize("failure", ["prune", "replay"])
def test_native_failure_restores_before_propagating(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    script = _Script(monkeypatch, failure)
    with pytest.raises(RuntimeError) as caught:
        script.run(phase_timing=script.timer)
    assert caught.value is script.error
    assert script.trace[-3:] == [failure, "tick", "restore"]
    assert script.stub.hidden_dim == 2 and script.stub._sleep_events == 0
    assert script.timer.snapshot() == [
        {"stage": stage, "elapsed_ns": 6, "raised": stage == failure}
        for stage in _STAGES[: _STAGES.index(failure) + 1]
    ]


@pytest.mark.parametrize(
    ("limit", "error"),
    [
        ("max_hidden_width", native.HiddenWidthLimitExceeded),
        ("max_replay_examples", native.SleepReplayLimitExceeded),
    ],
)
def test_admission_refuses_before_any_stage(
    monkeypatch: pytest.MonkeyPatch, limit: str, error: type[Exception]
) -> None:
    script = _Script(monkeypatch)
    with pytest.raises(error):
        script.run(phase_timing=script.timer, **{limit: 2 if limit == "max_hidden_width" else 1})
    assert script.trace == ["snapshot", "restore"]
    assert script.timer.snapshot() == []


def test_disabled_sleep_consumes_timer_and_rejects_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _Script(monkeypatch)
    script.stub.config.sleep_mode = "disabled"
    assert script.run(phase_timing=script.timer) == "sleep_disabled"
    assert script.timer.snapshot() == []
    script.stub.config.sleep_mode = "components"
    with pytest.raises(ValueError):
        script.run(phase_timing=script.timer)
    with pytest.raises(ValueError):
        script.run(phase_timing=object())
    assert script.trace == []

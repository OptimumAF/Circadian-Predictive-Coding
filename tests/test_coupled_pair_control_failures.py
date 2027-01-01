"""One-shot refusals on scripted, uncorrected TRAIN transactions."""

from types import SimpleNamespace

import pytest

from src.core.coupled_train_pair import PairReceipt
from test_coupled_train_pair import Scenario, ScriptedTrace, _finished, _tick


class _TruthTrap:
    def __bool__(self) -> bool:
        raise AssertionError("an invalid mode must never be coerced")


def _spent(lane: Scenario) -> None:
    receipt = lane.receipt
    events = lane.events.copy()
    parameters = lane.owner._parameters
    # A failed control cannot be retried by switching to the corrected default.
    with pytest.raises(ValueError, match="already used"):
        lane.run()
    assert lane.receipt is receipt
    assert lane.events == events
    assert lane.owner._parameters is parameters


@pytest.mark.parametrize("mode", [0, 1, _TruthTrap()])
def test_invalid_mode_spends_pair_before_role_or_owner(
    monkeypatch: pytest.MonkeyPatch, mode: object
) -> None:
    lane = Scenario(monkeypatch)
    with pytest.raises(ValueError, match="corrected must be a bool"):
        lane.run(corrected=mode, role="guard", owner=object())
    assert lane.receipt == PairReceipt(started=True)
    assert lane.receipt.corrected is None
    assert not lane.events and not lane.traces
    assert lane.owner._parameters is lane.initial
    _spent(lane)


def test_control_still_requires_train_before_either_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    lane = Scenario(monkeypatch)
    with pytest.raises(ValueError, match="pair requires TRAIN"):
        lane.run(corrected=False, role="guard")
    assert lane.receipt.corrected is False
    assert lane.receipt.started and not lane.receipt.updates and not lane.receipt.complete
    assert not lane.traces and not lane.events
    assert lane.owner._parameters is lane.initial
    _spent(lane)


def _control_trace(
    self: ScriptedTrace,
    parameters: SimpleNamespace,
    features: object,
    targets: object,
    precisions: object,
    *,
    role: str,
    max_steps: int,
    learning_rate: float,
    policy: object,
    fit_correction: bool,
    initializer_from: object,
) -> SimpleNamespace:
    """Supply completed or interrupted trace records with no learner or fitting."""
    lane: Scenario = parameters.lane
    index = len(lane.traces)
    assert index < 2 and self not in lane.traces
    assert role == "train" and max_steps == 3 and learning_rate == 0.25
    assert fit_correction is False and initializer_from is None
    assert policy is lane.policy and precisions is lane.owner.precisions
    assert parameters is (lane.initial if index == 0 else lane.candidates[0])
    batch = lane.first if index == 0 else lane.second
    assert features is batch[0] and targets is batch[1]
    lane.traces.append(self)
    lane.events.append(f"trace{index + 1}")

    if lane.fault == "trace2" and index == 1:
        self.report = SimpleNamespace(
            diagnostics=None,
            iterations=(_tick("initial"), _tick("accepted"), _tick("incomplete", False)),
            gradient_norm_evaluations=2,
            energy_comparisons=1,
        )
        raise lane.problem

    detail = lane.diagnostics[index]
    self.report = _finished(detail)
    if lane.fault == "work1" and index == 0:
        self.correction_work = lane.work[0]
    if lane.fault == "offsets2" and index == 1:
        self._offsets = lane.seal
    return SimpleNamespace(
        diagnostics=detail,
        latents=lane.latents[index],
        evaluation=SimpleNamespace(parameter_gradients=lane.gradients[index]),
    )


@pytest.mark.parametrize(
    ("fault", "error", "message"),
    [
        ("fallback1", ValueError, "requires accepted work without fallback"),
        ("zero2", ValueError, "requires accepted work without fallback"),
        ("work1", ValueError, "unexpected TRAIN correction"),
        ("offsets2", ValueError, "unexpected TRAIN correction"),
        ("trace2", RuntimeError, "scripted refusal"),
        ("prepare2", RuntimeError, "scripted refusal"),
        ("publish2", RuntimeError, "scripted refusal"),
        ("refused2", ValueError, "publication mismatch"),
    ],
)
def test_control_preserves_the_exact_reached_prefix(
    monkeypatch: pytest.MonkeyPatch, fault: str, error: type[Exception], message: str
) -> None:
    lane = Scenario(monkeypatch, fault=fault)
    monkeypatch.setattr(ScriptedTrace, "run", _control_trace)
    with pytest.raises(error, match=message) as failed:
        lane.run(corrected=False)
    if error is RuntimeError:
        assert failed.value is lane.problem

    receipt: PairReceipt = lane.receipt
    assert receipt.started and receipt.corrected is False and not receipt.complete
    index = int(fault.endswith("2"))
    assert len(receipt.updates) == len(lane.traces) == index + 1
    expected = ["trace1"]
    if index:
        expected += ["prepare1", "publish1", "trace2"]
        first = receipt.updates[0]
        assert first.trace_returned and first.prepare_returned and first.published
        assert first.diagnostics is lane.diagnostics[0] and first.correction_work is None
    assert lane.owner._parameters is (lane.candidates[0] if index else lane.initial)

    row = receipt.updates[index]
    assert row.trace_attempted and not row.published
    assert row.correction_work is (lane.work[0] if fault == "work1" else None)
    if fault == "trace2":
        assert not row.trace_returned and row.diagnostics is None
        assert (row.attempted_steps, row.accepted_steps) == (2, 1)
        assert (row.energy_evaluations, row.energy_returns) == (3, 2)
        assert (row.gradient_norm_evaluations, row.energy_comparisons) == (2, 1)
    else:
        detail = row.diagnostics
        assert row.trace_returned and detail is not None and detail is lane.diagnostics[index]
        assert row.attempted_steps == detail.attempted_steps
        assert row.accepted_steps == detail.accepted_steps
        assert row.energy_evaluations == row.energy_returns == detail.energy_evaluations

    prepared = fault in ("prepare2", "publish2", "refused2")
    published_call = fault in ("publish2", "refused2")
    if prepared:
        expected.append("prepare2")
    if published_call:
        expected.append("publish2")
    assert row.prepare_attempted is prepared
    assert row.prepare_returned is published_call
    assert row.publish_attempted is published_call
    assert lane.events == expected
    _spent(lane)

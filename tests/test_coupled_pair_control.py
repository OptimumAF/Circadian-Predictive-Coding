"""Check both TRAIN pair modes with identity tokens and scripted trace returns."""

from types import SimpleNamespace

import pytest

from src.core import coupled_train_pair as api
from test_coupled_train_pair import Scenario, ScriptedTrace, _finished


class _ControlTrace(ScriptedTrace):
    """Refuse any offset exchange in the ordinary feedforward control."""

    def run(
        self,
        parameters,
        features,
        targets,
        precisions,
        *,
        role,
        max_steps,
        learning_rate,
        policy,
        fit_correction=False,
        initializer_from=None,
    ):
        lane = parameters.lane
        index = len(lane.traces)
        assert lane.receipt.corrected is False and not lane.receipt.complete
        assert index in (0, 1) and self not in lane.traces
        assert fit_correction is False and initializer_from is None
        assert self.correction_work is None and self._offsets is None
        assert role == "train" and max_steps == 3 and learning_rate == 0.25
        assert policy is lane.policy and precisions is lane.owner.precisions
        assert parameters is lane.owner._parameters
        if index == 0:
            assert parameters is lane.initial and not lane.events
            batch = lane.first
        else:
            assert lane.events == ["trace1", "prepare1", "publish1"]
            assert parameters is lane.candidates[0]
            batch = lane.second
        assert features is batch[0] and targets is batch[1]
        lane.traces.append(self)
        lane.events.append(f"trace{index + 1}")
        detail = lane.diagnostics[index]
        self.report = _finished(detail)
        return SimpleNamespace(
            diagnostics=detail,
            latents=lane.latents[index],
            evaluation=SimpleNamespace(parameter_gradients=lane.gradients[index]),
        )


@pytest.mark.parametrize("mode", [False, True, None], ids=["control", "corrected", "omitted"])
def test_mode_only_changes_the_correction_route(monkeypatch, mode: bool | None) -> None:
    lane = Scenario(monkeypatch)
    initial = lane.receipt
    if mode is False:
        monkeypatch.setattr(api, "TrainIterationTrace", _ControlTrace)

    receipt = lane.run() if mode is None else lane.run(corrected=mode)

    assert initial.corrected is None and not initial.started
    assert receipt is lane.receipt and receipt.started and receipt.complete
    assert receipt.corrected is (mode is not False)
    assert lane.events == ["trace1", "prepare1", "publish1", "trace2", "prepare2", "publish2"]
    assert lane.owner._parameters is lane.candidates[1]
    first, second = lane.traces
    assert first is not second and second._offsets is None
    assert first._offsets is (None if mode is False else lane.seal)
    work = (None, None) if mode is False else lane.work
    for row, detail, reservation in zip(receipt.updates, lane.diagnostics, work, strict=True):
        assert row.diagnostics is detail and row.correction_work is reservation
        assert row.trace_attempted and row.trace_returned
        assert row.prepare_attempted and row.prepare_returned
        assert row.publish_attempted and row.published
        assert row.attempted_steps == row.accepted_steps == row.energy_comparisons == 3
        assert row.energy_evaluations == row.energy_returns == row.gradient_norm_evaluations == 4

    # Switching modes never buys a second pair or rewrites the selected mode.
    with pytest.raises(ValueError):
        lane.run(corrected=mode is False)
    assert lane.receipt is receipt and lane.owner._parameters is lane.candidates[1]
    assert len(lane.events) == 6


def test_legacy_positional_receipt_leaves_the_mode_unspecified() -> None:
    updates = (api.UpdateReceipt(),)
    legacy = api.PairReceipt(True, updates, False)
    assert legacy.started and legacy.updates == updates and not legacy.complete
    assert legacy.corrected is None

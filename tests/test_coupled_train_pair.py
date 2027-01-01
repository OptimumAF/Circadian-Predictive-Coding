"""TRAIN-pair call scripts. Stand-ins transfer only opaque identities and scalar receipts."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from src.core import coupled_train_pair as api
from src.core.coupled_inference import CoupledInferenceDiagnostics, CoupledInferencePolicy
from src.core.coupled_train_correction import CorrectionWork


class Token:
    """Identity only. No numerical protocol."""


class Owner:
    def __init__(self, lane):
        self.lane = lane
        self._parameters = lane.initial
        self.precisions = (1.0, 2.0)

    def _prepare_parameters(self, gradients, rate, X, y, latents):
        lane = self.lane
        step = len(lane.traces)
        lane.events.append(f"prepare{step}")
        data = lane.first if step == 1 else lane.second
        assert X is data[0] and y is data[1]
        assert rate == 0.125 and gradients is lane.gradients[step - 1]
        assert latents is lane.latents[step - 1]
        if lane.fault == f"prepare{step}":
            raise lane.problem
        return lane.candidates[step - 1]

    def _publish_training_state(self, candidate, raw_gradients):
        lane = self.lane
        step = len(lane.traces)
        lane.events.append(f"publish{step}")
        assert candidate is lane.candidates[step - 1]
        assert raw_gradients is lane.gradients[step - 1]
        if lane.fault == f"publish{step}":
            raise lane.problem
        if lane.fault != f"refused{step}":
            self._parameters = candidate


class ScriptedTrace:
    def __init__(self):
        self.report: Any = None
        self.correction_work: CorrectionWork | None = None
        self._offsets: Token | None = None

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
        step = len(lane.traces) + 1
        assert step in (1, 2) and self not in lane.traces
        assert parameters is lane.owner._parameters and precisions is lane.owner.precisions
        assert role == "train" and max_steps == 3 and learning_rate == 0.25
        assert policy is lane.policy and fit_correction is (step == 1)

        if step == 1:
            assert parameters is lane.initial and initializer_from is None
            data = lane.first
        else:
            assert lane.events == ["trace1", "prepare1", "publish1"]
            assert parameters is lane.candidates[0]
            assert initializer_from is lane.traces[0]
            assert initializer_from._offsets is lane.seal
            data = lane.second
        assert features is data[0] and targets is data[1]
        lane.traces.append(self)
        lane.events.append(f"trace{step}")

        diag = lane.diagnostics[step - 1]
        if step == 2:
            if lane.fault == "preapply2":
                raise lane.problem
            self.correction_work = lane.work[1]
            if lane.fault == "apply2":
                raise lane.problem
        if lane.fault == f"trace{step}":
            self.report = SimpleNamespace(
                diagnostics=None,
                iterations=(_tick("initial"), _tick("accepted"), _tick("incomplete", False)),
                gradient_norm_evaluations=2,
                energy_comparisons=1,
            )
            raise lane.problem

        self.report = _finished(diag)
        if step == 1 and not diag.used_fallback and diag.accepted_steps:
            self.correction_work = lane.work[0]
            if lane.fault == "fit1":
                raise lane.problem
            if lane.fault != "unfitted1":
                self._offsets = lane.seal
        if lane.fault == f"missing{step}":
            self.correction_work = None
        if lane.fault == f"drift{step}":
            lane.owner._parameters = lane.drift
        return SimpleNamespace(
            diagnostics=diag,
            latents=lane.latents[step - 1],
            evaluation=SimpleNamespace(parameter_gradients=lane.gradients[step - 1]),
        )


def _tick(status, returned=True):
    return SimpleNamespace(status=status, evaluation_attempted=True, evaluation_returned=returned)


def _finished(diag):
    rows = (_tick("initial"),) + (_tick("accepted"),) * diag.accepted_steps
    if diag.used_fallback:
        rows += (_tick("rejected"),)
    return SimpleNamespace(
        diagnostics=diag,
        iterations=rows,
        gradient_norm_evaluations=diag.gradient_norm_evaluations,
        energy_comparisons=diag.energy_comparisons,
    )


def _detail(fault):
    good = CoupledInferenceDiagnostics("max_steps", 3, 3, 4, 4, 3, 2.0, 1.0, 0.25, False)
    if fault == "fallback":
        return replace(
            good,
            reason="energy_increase",
            accepted_steps=2,
            gradient_norm_evaluations=3,
            used_fallback=True,
        )
    if fault == "zero":
        return CoupledInferenceDiagnostics("max_steps", 0, 0, 1, 1, 0, 2.0, 2.0, 0.25, False)
    return good


class Scenario:
    """One opaque lane shared with second-call and boundary controls."""

    def __init__(self, monkeypatch, fault=None):
        monkeypatch.setattr(api, "CoupledPredictiveCodingNetwork", Owner)
        monkeypatch.setattr(api, "TrainIterationTrace", ScriptedTrace)
        self.fault = fault
        self.problem = RuntimeError("scripted refusal")
        self.events: list[str] = []
        self.traces: list[ScriptedTrace] = []
        self.initial = SimpleNamespace(lane=self)
        self.candidates = (SimpleNamespace(lane=self), SimpleNamespace(lane=self))
        self.drift = Token()
        self.gradients = (Token(), Token())
        self.latents = ((Token(), Token()), (Token(), Token()))
        self.seal = Token()
        self.work = (CorrectionWork("fit", 2, (3, 1)), CorrectionWork("apply", 1, (3, 1)))
        self.diagnostics = (
            _detail(fault[:-1] if fault and fault.endswith("1") else None),
            _detail(fault[:-1] if fault and fault.endswith("2") else None),
        )
        self.policy = CoupledInferencePolicy(gradient_tolerance=None)
        self.first = (Token(), Token())
        self.second = (Token(), Token())
        self.owner = Owner(self)
        self.pair = api.TrainPair()

    @property
    def receipt(self):
        return self.pair.receipt

    def run(self, **overrides):
        options: dict[str, Any] = dict(
            role="train",
            max_steps=3,
            learning_rate=0.125,
            inference_learning_rate=0.25,
            policy=self.policy,
        )
        options.update(overrides)
        owner = options.pop("owner", self.owner)
        first = options.pop("first", self.first)
        second = options.pop("second", self.second)
        return self.pair.run(owner, first, second, **options)


def test_two_fresh_traces_transfer_the_first_fit_after_its_commit(monkeypatch):
    lane = Scenario(monkeypatch)
    result = lane.run()
    assert result is lane.receipt and result.started and result.complete
    assert lane.events == ["trace1", "prepare1", "publish1", "trace2", "prepare2", "publish2"]
    first, second = lane.traces
    assert first is not second and first._offsets is lane.seal and second._offsets is None
    assert lane.owner._parameters is lane.candidates[1]
    assert tuple(row.correction_work for row in result.updates) == lane.work
    assert tuple(row.diagnostics for row in result.updates) == lane.diagnostics
    for row in result.updates:
        assert row.trace_attempted and row.trace_returned
        assert row.prepare_attempted and row.prepare_returned
        assert row.publish_attempted and row.published
        assert row.attempted_steps == row.accepted_steps == row.energy_comparisons == 3
        assert row.energy_evaluations == row.energy_returns == row.gradient_norm_evaluations == 4


@pytest.mark.parametrize(
    "fault",
    [
        "trace1",
        "fit1",
        "fallback1",
        "zero1",
        "missing1",
        "unfitted1",
        "prepare1",
        "publish1",
        "refused1",
    ],
)
def test_first_refusal_never_consumes_the_second_batch(monkeypatch, fault):
    lane = Scenario(monkeypatch, fault=fault)
    if fault in ("trace1", "fit1", "prepare1", "publish1"):
        with pytest.raises(RuntimeError) as failed:
            lane.run()
        assert failed.value is lane.problem
    else:
        with pytest.raises(ValueError):
            lane.run()
    assert lane.owner._parameters is lane.initial and len(lane.traces) == 1
    receipt = lane.receipt
    assert receipt.started and not receipt.complete
    (row,) = receipt.updates
    prepared = fault in ("prepare1", "publish1", "refused1")
    ready = fault in ("publish1", "refused1")
    assert row.trace_attempted and row.trace_returned is (fault not in ("trace1", "fit1"))
    assert row.prepare_attempted is prepared and row.prepare_returned is ready
    assert row.publish_attempted is ready and not row.published
    expected = ["trace1"]
    if prepared:
        expected.append("prepare1")
    if ready:
        expected.append("publish1")
    assert lane.events == expected

    if fault == "trace1":
        assert row.diagnostics is None
        assert (row.attempted_steps, row.accepted_steps) == (2, 1)
        assert (row.energy_evaluations, row.energy_returns) == (3, 2)
        assert (row.gradient_norm_evaluations, row.energy_comparisons) == (2, 1)
    else:
        assert row.diagnostics == lane.diagnostics[0]
        assert (
            row.energy_returns == row.energy_evaluations == lane.diagnostics[0].energy_evaluations
        )

    if fault in ("trace1", "fallback1", "zero1", "missing1"):
        assert row.correction_work is None
    else:
        assert row.correction_work == lane.work[0]
    if fault == "fallback1":
        assert lane.diagnostics[0].used_fallback and row.accepted_steps == 2
    if fault == "fit1":
        assert not row.trace_returned and row.accepted_steps == 3
        assert lane.traces[0]._offsets is None

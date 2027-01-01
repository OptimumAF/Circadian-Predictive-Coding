"""Scripted boundary markers only. No backend, numerical helper or host clock."""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.core import categorical_pc_inference as bounded
from src.core import categorical_pc_weighted as weighted
from src.core.categorical_phase_timing import CategoricalPhaseTiming
from src.core.coupled_inference import CoupledInferencePolicy
from src.core.learner_ports import TrainingUpdateFailed

FALLBACKS = ("energy_increase", "nonfinite_candidate", "numerical_failure")
TICKS = (10, 17, 21, 34)
PARTS = ("prior", "held", "class", "target", "scale", True)
UPDATE = object()


def phase(name, duration, *, raised=False):
    return {"stage": name, "elapsed_ns": duration, "raised": raised}


class Token:
    """Opaque borrowed identity. Only its first dimension and ownership calls are relevant."""

    shape = (2,)

    def __init__(self, script, key):
        self.script, self.key = script, key

    def detach(self):
        self.script.events.append(("detach", self.key))
        return self

    def clone(self):
        self.script.events.append(("clone", self.key))
        if self.script.stop == "clone":
            raise self.script.error
        return self.key


class Script:
    def __init__(self, monkeypatch):
        self.events: list[Any] = []
        self.tokens = tuple(Token(self, index) for index in range(6))
        self.reason = "max_steps"
        self.stop = ""
        self.error: Exception = FloatingPointError("literal refusal")
        self.values: tuple[Any, ...] = TICKS
        self.reads = 0
        self.timing = CategoricalPhaseTiming(clock=self.clock)
        self.policy = CoupledInferencePolicy()
        self.backend = SimpleNamespace(no_grad=self.no_grad)

        def unexpected(*args, **kwargs):
            pytest.fail("unexpected native dependency or numerical dispatch")

        # Replace both local loader aliases before entry. Admission, iteration
        # and the separate weighted finalizer all stop at invented values.
        monkeypatch.setattr(weighted, "require_torch", unexpected)
        monkeypatch.setattr(bounded, "require_torch", self.loader)
        monkeypatch.setattr(bounded, "_inputs", self.inputs)
        monkeypatch.setattr(bounded, "_relax", self.relax)
        monkeypatch.setattr(bounded, "_finish", self.finish)

    def clock(self):
        self.events.append("stamp")
        assert self.reads < len(self.values)
        value = self.values[self.reads]
        self.reads += 1
        if isinstance(value, Exception):
            raise value
        return value

    def inputs(self, *args):
        self.events.append("admit")
        assert args[:2] == self.tokens[:2] and args[2] == self.tokens[2:]
        if self.stop == "inputs":
            raise self.error
        return (1.0, 1.0)

    def loader(self):
        self.events.append("load")
        return self.backend

    @contextmanager
    def no_grad(self):
        self.events.append("enter")
        try:
            yield
        finally:
            self.events.append("exit")

    def relax(self, backend, features, targets, parameters, weights, steps, rate, policy, work):
        self.events.append("relax")
        assert backend is self.backend and policy is self.policy
        assert (features, targets, parameters) == (0, 1, (2, 3, 4, 5))
        assert (weights, steps, rate) == ((1.0, 1.0), 1, 0.125)
        work["initial_prior_evaluations_attempted"] = 1
        if self.stop == "relax":
            raise self.error
        work["initial_prior_evaluations_completed"] = 1
        rejected = self.reason in FALLBACKS
        work["attempted_steps"] = 1
        work["attempted_latent_row_iterations"] = 2
        work["accepted_steps"] = 0 if rejected else 1
        work["accepted_latent_row_iterations"] = 0 if rejected else 2
        work["rejected_steps"] = int(rejected)
        work["used_fallback"] = rejected
        return PARTS, (self.reason, 3.0, 3.0 if rejected else 2.0, 0.0)

    def finish(self, backend, features, targets, parameters, *tail, work):
        self.events.append("finish")
        assert backend is self.backend
        assert (features, targets, parameters) == (0, 1, (2, 3, 4, 5))
        assert tail == (*PARTS, 0.25, 0 if self.reason in FALLBACKS else 1)
        work["parameter_gradient_evaluations_attempted"] = 1
        if self.stop == "finish":
            raise self.error
        work["parameter_gradient_evaluations_completed"] = 1
        return UPDATE

    def call(self, *, role="train", **ports):
        return bounded.bounded_class_weighted_pc_update(
            self.tokens[0],
            self.tokens[1],
            (self.tokens[2], self.tokens[3], self.tokens[4], self.tokens[5]),
            class_weights=(1.0, 1.0),
            learning_rate=0.25,
            inference_steps=1,
            inference_learning_rate=0.125,
            role=role,
            policy=self.policy,
            **ports,
        )

    def expected(self, *, timed=True, initial_failure=False):
        events: list[Any] = ["admit", "load", "enter"]
        for key in range(6):
            events.extend([("detach", key), ("clone", key)])
        phases = ["relax"] if initial_failure else ["relax", "finish"]
        for helper in phases:
            events.extend(["stamp", helper, "stamp"] if timed else [helper])
        return [*events, "exit"]


@pytest.fixture
def script(monkeypatch):
    return Script(monkeypatch)


def test_default_port_keeps_direct_order(script, monkeypatch):
    def unexpected_wrapper(*args, **kwargs):
        pytest.fail("untimed entry tried to install an observer")

    monkeypatch.setattr(CategoricalPhaseTiming, "_wrap", unexpected_wrapper)
    result = script.call()
    assert result.update is UPDATE
    assert result.diagnostics.reason == "max_steps"
    assert script.events == script.expected(timed=False)
    assert script.reads == 0 and script.timing.snapshot() == []


def test_two_distinct_intervals_detached_work_and_spent_observer(script):
    result = script.call(timing=script.timing)
    assert result.update is UPDATE
    assert result.diagnostics.rows == 2 and result.diagnostics.accepted_steps == 1
    assert result.diagnostics.work["parameter_gradient_evaluations_completed"] == 1
    assert not result.diagnostics.used_fallback
    before = [phase("relaxation", 7), phase("proposal", 13)]
    detached = script.timing.snapshot()
    assert detached == before
    detached[0]["stage"] = "changed"
    detached.pop()
    with pytest.raises(ValueError):
        script.call(timing=script.timing)
    assert script.events == script.expected()
    assert script.reads == 4 and script.timing.snapshot() == before


@pytest.mark.parametrize("reason", FALLBACKS)
def test_scripted_safety_return_still_pays_for_proposal(script, reason):
    script.reason = reason
    result = script.call(timing=script.timing)
    assert result.update is UPDATE
    diagnostics = result.diagnostics
    assert diagnostics.reason == reason and diagnostics.used_fallback is True
    assert diagnostics.rejected_steps == 1 and diagnostics.accepted_steps == 0
    assert diagnostics.attempted_latent_row_iterations == 2
    assert diagnostics.accepted_latent_row_iterations == 0
    assert script.timing.snapshot() == [phase("relaxation", 7), phase("proposal", 13)]
    assert script.events == script.expected() and script.reads == 4


def test_zero_width_clock_intervals_are_valid_even_at_convergence(script):
    script.reason = "gradient_tolerance"
    script.values = (3, 3, 3, 3)
    result = script.call(timing=script.timing)
    assert result.diagnostics.reason == script.reason
    assert script.timing.snapshot() == [phase("relaxation", 0), phase("proposal", 0)]
    assert script.events == script.expected() and script.reads == 4


@pytest.mark.parametrize(
    "stage,unexpected", [("relax", False), ("finish", False), ("finish", True)]
)
def test_preserve_original_failure_chain_and_attempted_work(script, stage, unexpected):
    script.stop = stage
    if unexpected:
        script.error = RuntimeError("inert final refusal")
    with pytest.raises(TrainingUpdateFailed) as stopped:
        script.call(timing=script.timing)
    assert stopped.value.__cause__ is script.error
    assert stopped.value.definition == weighted.OBJECTIVE
    work = stopped.value.work
    assert work["rows"] == 2 and work["initial_prior_evaluations_attempted"] == 1
    assert work["failure_work_may_be_unobserved"] is unexpected
    initial = stage == "relax"
    assert work["initial_prior_evaluations_completed"] == int(not initial)
    assert work["parameter_gradient_evaluations_attempted"] == int(not initial)
    assert work["parameter_gradient_evaluations_completed"] == 0
    expected = [phase("relaxation", 7, raised=initial)]
    if not initial:
        expected.append(phase("proposal", 13, raised=True))
    assert script.timing.snapshot() == expected
    assert script.events == script.expected(initial_failure=initial)
    assert script.reads == (2 if initial else 4)


@pytest.mark.parametrize("stage", ["role", "type", "inputs", "clone"])
def test_refuse_before_first_phase_without_fake_intervals(script, stage):
    script.stop = stage
    script.error = ValueError("admission or ownership marker")
    if stage == "clone":
        with pytest.raises(TrainingUpdateFailed) as stopped:
            script.call(timing=script.timing)
        assert stopped.value.__cause__ is script.error
        assert stopped.value.work["initial_prior_evaluations_attempted"] == 0
        assert script.events == ["admit", "load", "enter", ("detach", 0), ("clone", 0), "exit"]
    else:
        with pytest.raises(ValueError) as refused:
            script.call(
                role="evaluation" if stage == "role" else "train",
                timing=object() if stage == "type" else script.timing,
            )
        if stage == "inputs":
            assert refused.value is script.error
            assert script.events == ["admit"]
        else:
            assert script.events == []
    assert script.reads == 0 and script.timing.snapshot() == []


@pytest.mark.parametrize(
    "values,relaxation,proposal",
    [
        ((RuntimeError("no stamp"), 17, 21, 34), None, 13),
        ((True, 17, 21, 34), None, 13),
        ((10, 17, 21, 34.0), 7, None),
        ((-1, 17, 21, 34), None, 13),
        ((10, 17, 21, 20), 7, None),
    ],
)
def test_unusable_clock_does_not_discard_or_repeat_a_proposal(script, values, relaxation, proposal):
    script.values = values
    result = script.call(timing=script.timing)
    assert result.update is UPDATE and result.diagnostics.accepted_steps == 1
    assert not result.diagnostics.failure_work_may_be_unobserved
    assert script.events == script.expected() and script.reads == 4
    assert script.timing.snapshot() == [
        phase("relaxation", relaxation),
        phase("proposal", proposal),
    ]

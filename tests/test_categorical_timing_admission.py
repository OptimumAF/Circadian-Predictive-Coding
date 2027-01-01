"""Admission and refusal controls with the existing inert categorical script."""

from typing import Any

import pytest

from src.core import categorical_pc_inference as bounded
from src.core.categorical_phase_timing import CategoricalPhaseTiming
from src.core.coupled_inference import CoupledInferencePolicy
from src.core.learner_ports import TrainingUpdateFailed
from test_categorical_phase_timing import UPDATE, Script, phase


@pytest.mark.parametrize("alias", [0, 1])
def test_integer_alias_is_not_consent(alias: Any) -> None:
    def forbidden() -> int:
        raise AssertionError("constructor read the clock")

    with pytest.raises(ValueError):
        CategoricalPhaseTiming(clock=forbidden, capture_metadata=alias)


@pytest.mark.parametrize("explicit", [False, True])
def test_opt_out_keeps_original_tokens_and_receipt_shape(
    monkeypatch: pytest.MonkeyPatch, explicit: bool
) -> None:
    # These opaque tokens intentionally have no dtype and no second dimension.
    script = Script(monkeypatch)
    timer = (
        CategoricalPhaseTiming(script.clock, capture_metadata=False) if explicit else script.timing
    )
    assert timer.metadata() is None
    assert script.call(timing=timer).update is UPDATE
    assert timer.metadata() is None
    assert script.events == script.expected() and script.reads == 4
    assert timer.snapshot() == [phase("relaxation", 7), phase("proposal", 13)]


@pytest.mark.parametrize("refusal", ["role", "inputs", "min_steps"])
def test_refused_request_exposes_no_descriptor(
    monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    script = Script(monkeypatch)
    timer = CategoricalPhaseTiming(script.clock, capture_metadata=True)

    def forbidden() -> None:
        pytest.fail("rejected request reached the proposal loader")

    monkeypatch.setattr(bounded, "require_torch", forbidden)
    if refusal == "inputs":
        # Simulate the input port rejecting incompatible storage. The tokens
        # still have no metadata, so even a premature descriptor read fails.
        script.stop = "inputs"
        script.error = ValueError("incompatible storage marker")
    elif refusal == "min_steps":
        script.policy = CoupledInferencePolicy(min_steps=2)
    assert timer.metadata() is None
    with pytest.raises(ValueError) as raised:
        script.call(role="evaluation" if refusal == "role" else "train", timing=timer)
    if refusal == "inputs":
        assert raised.value is script.error
    elif refusal == "min_steps":
        assert "min_steps" in str(raised.value)
    assert script.events == ([] if refusal == "role" else ["admit"])
    assert timer.metadata() is None and timer.snapshot() == []
    assert script.reads == 0


@pytest.mark.parametrize("stop", ["loader", "relax", "finish"])
def test_admitted_descriptor_survives_failure_without_extra_work(
    monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    script = Script(monkeypatch)
    shapes = ((2, 3), (2,), (3, 4), (1, 4), (4, 2), (1, 2))
    for index, (token, shape) in enumerate(zip(script.tokens, shapes, strict=True)):
        monkeypatch.setattr(token, "shape", shape)
        dtype = "torch.int64" if index == 1 else "torch.float32"
        monkeypatch.setattr(token, "dtype", dtype, raising=False)
    timer = CategoricalPhaseTiming(script.clock, capture_metadata=True)
    expected = {
        "batch_rows": 2,
        "input_width": 3,
        "hidden_width": 4,
        "classes": 2,
        "feature_dtype": "torch.float32",
        "parameter_dtype": "torch.float32",
        "target_dtype": "torch.int64",
    }
    assert timer.metadata() is None
    if stop == "loader":
        error = RuntimeError("invented loader refusal")

        def refuse() -> None:
            assert timer.metadata() == expected
            raise error

        monkeypatch.setattr(bounded, "require_torch", refuse)
        with pytest.raises(RuntimeError) as refused:
            script.call(timing=timer)
        assert refused.value is error
        assert script.events == ["admit"]
        assert timer.snapshot() == [] and script.reads == 0
    else:
        script.stop = stop
        with pytest.raises(TrainingUpdateFailed) as failed:
            script.call(timing=timer)
        assert failed.value.__cause__ is script.error
        initial = stop == "relax"
        receipts = [phase("relaxation", 7, raised=initial)]
        if not initial:
            receipts.append(phase("proposal", 13, raised=True))
        assert timer.snapshot() == receipts
        assert script.events == script.expected(initial_failure=initial)
        assert script.reads == (2 if initial else 4)
    assert timer.metadata() == expected

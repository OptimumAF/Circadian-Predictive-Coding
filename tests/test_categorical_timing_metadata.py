"""Admitted storage labels on inert tokens with the existing scripted phase boundaries."""

from typing import Any
from weakref import ref

import pytest

from src.core import categorical_pc_inference as bounded
from src.core.categorical_phase_timing import CategoricalPhaseTiming
from test_categorical_phase_timing import PARTS, UPDATE, Script, phase


class Dimension(int):
    """A borrowed dimension must become an ordinary int."""


class Storage:
    def __init__(self, label: str) -> None:
        self.label = label

    def __str__(self) -> str:
        return self.label


def _describe(tokens: tuple[Any, ...], b: int, d: int, h: int, c: int, dtype: str) -> None:
    shapes = ((b, d), (b,), (d, h), (1, h), (h, c), (1, c))
    for index, (token, shape) in enumerate(zip(tokens, shapes, strict=True)):
        token.shape = tuple(Dimension(width) for width in shape)
        token.dtype = Storage("torch.int64" if index == 1 else dtype)


@pytest.mark.parametrize(
    ("rows", "width", "hidden", "classes", "dtype"),
    [(3, 11, 5, 4, "torch.float32"), (7, 13, 9, 6, "torch.float64")],
)
def test_should_publish_admitted_scalars_before_ownership_without_extra_phase_work(
    monkeypatch, rows, width, hidden, classes, dtype
) -> None:
    script: Any = Script(monkeypatch)
    _describe(script.tokens, rows, width, hidden, classes, dtype)
    expected = dict(
        batch_rows=rows,
        input_width=width,
        hidden_width=hidden,
        classes=classes,
        feature_dtype=dtype,
        parameter_dtype=dtype,
        target_dtype="torch.int64",
    )
    weights = (1.0,) * classes
    timing = CategoricalPhaseTiming(clock=script.clock, capture_metadata=True)

    def admit(*args):
        assert timing.metadata() is None
        script.inputs(*args)
        assert args[3] == weights
        return weights

    def load():
        assert timing.metadata() == expected
        assert script.events == ["admit"]
        return script.loader()

    def relax(backend, features, targets, parameters, admitted, steps, rate, policy, work):
        # The shared two-row script fixes both its weights and row charges.
        assert backend is script.backend and policy is script.policy
        assert (features, targets, parameters) == (0, 1, (2, 3, 4, 5))
        assert (admitted, steps, rate) == (weights, 1, 0.125)
        assert work["rows"] == rows
        script.events.append("relax")
        work.update(
            initial_prior_evaluations_attempted=1,
            initial_prior_evaluations_completed=1,
            attempted_steps=1,
            accepted_steps=1,
            attempted_latent_row_iterations=rows,
            accepted_latent_row_iterations=rows,
        )
        return PARTS, ("max_steps", 3.0, 2.0, 0.0)

    monkeypatch.setattr(bounded, "_inputs", admit)
    monkeypatch.setattr(bounded, "require_torch", load)
    monkeypatch.setattr(bounded, "_relax", relax)
    result = bounded.bounded_class_weighted_pc_update(
        script.tokens[0],
        script.tokens[1],
        script.tokens[2:],
        class_weights=weights,
        learning_rate=0.25,
        inference_steps=1,
        inference_learning_rate=0.125,
        role="train",
        policy=script.policy,
        timing=timing,
    )
    assert result.update is UPDATE and result.diagnostics.rows == rows
    snapshot = timing.metadata()
    assert snapshot is not None and snapshot == expected
    for key, value in expected.items():
        assert type(snapshot[key]) is type(value)
    snapshot.clear()
    script.tokens[0].shape = (1, 1)
    script.tokens[1].dtype.label = "changed"
    script.tokens[2].dtype.label = "changed"
    assert timing.metadata() == expected
    assert timing.snapshot() == [phase("relaxation", 7), phase("proposal", 13)]
    assert script.reads == 4 and script.events == script.expected()


def test_should_release_borrowed_inputs_and_dtype_objects_while_timer_remains_live(
    monkeypatch,
) -> None:
    script: Any = Script(monkeypatch)
    _describe(script.tokens, 2, 17, 11, 2, "torch.float64")
    borrowed = [ref(item) for token in script.tokens for item in (token, token.dtype)]
    # A clock bound to the script would itself retain the input owner.
    ticks = iter((1, 2, 3, 4))
    timing = CategoricalPhaseTiming(clock=ticks.__next__, capture_metadata=True)
    assert script.call(timing=timing).update is UPDATE
    script.tokens = ()
    assert all(reference() is None for reference in borrowed)
    assert timing.metadata() == dict(
        batch_rows=2,
        input_width=17,
        hidden_width=11,
        classes=2,
        feature_dtype="torch.float64",
        parameter_dtype="torch.float64",
        target_dtype="torch.int64",
    )

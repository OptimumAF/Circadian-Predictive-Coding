"""Scripted admission, single-use and scalar ownership controls for one TRAIN pair."""

from dataclasses import FrozenInstanceError, fields
from typing import Any
from weakref import ref

import pytest

from src.core.coupled_inference import CoupledInferenceDiagnostics
from src.core.coupled_train_correction import CorrectionWork
from src.core.coupled_train_pair import PairReceipt, UpdateReceipt
from test_coupled_train_pair import Scenario


class TrainLabel(str):
    """Compares equal to the literal but does not have its exact type."""


class Batch(tuple):
    """The pair accepts an exact tuple for each batch."""


class Pretender:
    def __getattr__(self, name):
        pytest.fail(f"inspected an inadmissible owner: {name}")


def _spent(lane: Scenario) -> None:
    saved = lane.receipt
    state = lane.owner._parameters
    events = lane.events.copy()
    with pytest.raises(ValueError):
        lane.run()
    assert lane.events == events
    assert lane.owner._parameters is state
    assert lane.receipt is saved


@pytest.mark.parametrize(
    "fault",
    [
        "test-role",
        "role-case",
        "role-subclass",
        "wrong-owner",
        "derived-owner",
        "first-list",
        "second-arity",
        "second-subclass",
    ],
)
def test_should_claim_even_declined_pairs_before_any_trace_or_publication(monkeypatch, fault):
    lane = Scenario(monkeypatch)
    initial = lane.receipt
    options: dict[str, Any]
    if fault == "test-role":
        options = {"role": "final_test"}
    elif fault == "role-case":
        options = {"role": "TRAIN"}
    elif fault == "role-subclass":
        options = {"role": TrainLabel("train")}
    elif fault == "wrong-owner":
        options = {"owner": Pretender()}
    elif fault == "derived-owner":
        # Use only the scripted stand-in; never invoke a learner constructor.
        derived = type("Derived", (type(lane.owner),), {})
        options = {"owner": object.__new__(derived)}
    elif fault == "first-list":
        options = {"first": list(lane.first)}
    elif fault == "second-arity":
        options = {"second": lane.second[:1]}
    else:
        options = {"second": Batch(lane.second)}

    with pytest.raises(ValueError):
        lane.run(**options)
    assert initial == PairReceipt(False, (), False)
    assert lane.receipt == PairReceipt(True, (), False, corrected=True)
    assert lane.events == [] and lane.owner._parameters is lane.initial
    _spent(lane)


def test_should_freeze_both_publications_and_refuse_any_reentry(monkeypatch):
    lane = Scenario(monkeypatch)
    initial = lane.receipt
    completed = lane.run()
    assert completed is lane.receipt
    assert completed.complete and len(completed.updates) == 2
    assert initial == PairReceipt(False, (), False)
    with pytest.raises(FrozenInstanceError):
        setattr(completed, "updates", ())
    with pytest.raises(FrozenInstanceError):
        setattr(completed.updates[0], "published", False)
    with pytest.raises(AttributeError):
        setattr(lane.pair, "receipt", initial)
    _spent(lane)


def _check_scalar_tree(value: Any) -> None:
    if type(value) in (int, float, bool, str, type(None)):
        return
    if type(value) is tuple:
        for item in value:
            _check_scalar_tree(item)
        return
    assert type(value) in (PairReceipt, UpdateReceipt, CoupledInferenceDiagnostics, CorrectionWork)
    declared = {item.name for item in fields(value)}
    if hasattr(value, "__dict__"):
        assert set(vars(value)) == declared
    for name in declared:
        _check_scalar_tree(getattr(value, name))


def test_should_release_the_borrowed_owner_and_batches_with_the_full_receipt_live(monkeypatch):
    lane = Scenario(monkeypatch)
    borrowed = [ref(item) for item in (lane.owner, *lane.first, *lane.second)]
    completed = lane.run()
    del lane.owner, lane.first, lane.second
    assert all(reference() is None for reference in borrowed)
    assert lane.pair.receipt is completed
    assert not hasattr(lane.pair, "__dict__")
    assert type(lane.pair).__slots__ == ("_receipt",)
    assert {field.name for field in fields(completed)} == {
        "started",
        "updates",
        "complete",
        "corrected",
    }
    assert {field.name for field in fields(UpdateReceipt)} == {
        "trace_attempted",
        "trace_returned",
        "diagnostics",
        "correction_work",
        "attempted_steps",
        "accepted_steps",
        "energy_evaluations",
        "energy_returns",
        "gradient_norm_evaluations",
        "energy_comparisons",
        "prepare_attempted",
        "prepare_returned",
        "publish_attempted",
        "published",
    }
    _check_scalar_tree(completed)

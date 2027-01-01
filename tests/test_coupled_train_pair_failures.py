"""Second TRAIN call refusals on opaque scripts after one committed update."""

import pytest

from src.core.coupled_train_pair import UpdateReceipt
from test_coupled_train_pair import Scenario


THROUGH_SECOND_TRACE = ["trace1", "prepare1", "publish1", "trace2"]


def _partial(lane: Scenario, *later: str) -> UpdateReceipt:
    assert lane.events == [*THROUGH_SECOND_TRACE, *later]
    receipt = lane.receipt
    assert receipt.started and not receipt.complete
    fit, current = receipt.updates
    assert fit.trace_attempted and fit.trace_returned
    assert fit.diagnostics == lane.diagnostics[0]
    assert fit.correction_work == lane.work[0]
    assert fit.prepare_attempted and fit.prepare_returned
    assert fit.publish_attempted and fit.published
    assert current.trace_attempted and not current.published
    return current


def _no_candidate(current: UpdateReceipt) -> None:
    assert not current.prepare_attempted and not current.prepare_returned
    assert not current.publish_attempted and not current.published


@pytest.mark.parametrize("fault", ["preapply2", "apply2", "trace2"])
def test_failure_keeps_reservation_and_only_reported_work(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    lane = Scenario(monkeypatch, fault=fault)
    with pytest.raises(RuntimeError) as failed:
        lane.run()
    assert failed.value is lane.problem
    assert lane.owner._parameters is lane.candidates[0]
    current = _partial(lane)
    _no_candidate(current)
    assert not current.trace_returned and current.diagnostics is None
    assert current.correction_work == (None if fault == "preapply2" else lane.work[1])
    counters = (
        current.attempted_steps,
        current.accepted_steps,
        current.energy_evaluations,
        current.energy_returns,
        current.gradient_norm_evaluations,
        current.energy_comparisons,
    )
    # A refusal before the loop has no report. A failed final evaluation has
    # an attempt without a return, even though no diagnostics could be issued.
    if fault == "trace2":
        assert counters == (2, 1, 3, 2, 2, 1)
        before = lane.receipt
        with pytest.raises(ValueError):
            lane.run()
        assert lane.events == THROUGH_SECOND_TRACE
        assert lane.receipt == before
        assert lane.owner._parameters is lane.candidates[0]
    else:
        assert counters == (None, None, None, None, None, None)


@pytest.mark.parametrize("fault", ["fallback2", "zero2", "missing2"])
def test_completed_relaxation_can_still_be_ineligible_for_a_second_update(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    lane = Scenario(monkeypatch, fault=fault)
    with pytest.raises(ValueError):
        lane.run()
    assert lane.owner._parameters is lane.candidates[0]
    current = _partial(lane)
    _no_candidate(current)
    assert current.trace_returned
    assert current.correction_work == (None if fault == "missing2" else lane.work[1])
    detail = current.diagnostics
    assert detail is not None and detail == lane.diagnostics[1]
    assert current.energy_returns == current.energy_evaluations == detail.energy_evaluations
    assert current.attempted_steps == detail.attempted_steps
    assert current.accepted_steps == detail.accepted_steps
    if fault == "fallback2":
        # Even after accepting earlier proposals, a fallback forbids publication.
        assert detail.used_fallback and detail.accepted_steps > 0
    elif fault == "zero2":
        assert detail.accepted_steps == 0
    else:
        assert not detail.used_fallback and detail.accepted_steps > 0


@pytest.mark.parametrize("fault", ["prepare2", "publish2", "refused2"])
def test_candidate_boundaries_distinguish_attempt_return_and_commit(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    lane = Scenario(monkeypatch, fault=fault)
    if fault == "refused2":
        # The port returned normally without installing its candidate.
        with pytest.raises(ValueError):
            lane.run()
    else:
        with pytest.raises(RuntimeError) as failed:
            lane.run()
        assert failed.value is lane.problem
    assert lane.owner._parameters is lane.candidates[0]
    reached = ("prepare2",) if fault == "prepare2" else ("prepare2", "publish2")
    current = _partial(lane, *reached)
    assert current.trace_returned
    assert current.correction_work == lane.work[1]
    assert current.diagnostics == lane.diagnostics[1]
    assert current.energy_evaluations == current.energy_returns == 4
    assert current.prepare_attempted
    assert current.prepare_returned is (fault != "prepare2")
    assert current.publish_attempted is (fault != "prepare2")


def test_changed_owner_parameters_during_second_trace_are_not_overwritten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lane = Scenario(monkeypatch, fault="drift2")
    with pytest.raises(ValueError):
        lane.run()
    assert lane.owner._parameters is lane.drift
    current = _partial(lane)
    _no_candidate(current)
    assert current.trace_returned
    assert current.diagnostics == lane.diagnostics[1]
    assert current.correction_work == lane.work[1]

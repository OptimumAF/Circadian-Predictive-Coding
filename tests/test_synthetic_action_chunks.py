"""Handwritten command and receipt boundaries, with no controller or environment."""

from dataclasses import replace

import pytest

from src.core.continuous_demonstration import ContinuousActionSpec, ContinuousTransition
from src.core.synthetic_action_chunks import (
    ActionRequest,
    SyntheticCase,
    SyntheticTrace,
    reconcile_action_chunks,
)

_ARMS = ("frozen", "ordinary_adapter", "proposed")
_LOW, _MID, _HIGH = (-1.0, 0.0), (0.0, 0.5), (1.0, 1.0)


def _case():
    spec = ContinuousActionSpec(1, ("unit_a", "unit_b"), (-1.0, 0.0), (1.0, 1.0))
    return SyntheticCase(
        "alpha", "synthetic_prior", "pick", "reset_a", "first", "encode", "control", spec
    )


def _row(case, arm):
    request = ActionRequest(case.case_id + "_" + arm, (_LOW,), 1, False)
    transition = ContinuousTransition(0, (0.0,), _LOW, 1.0, (1.0,), True, False)
    return SyntheticTrace(case, arm, (request,), (transition,), (False,))


def _roster(case):
    return tuple(_row(case, arm) for arm in _ARMS)


def _check_first(case, altered):
    return reconcile_action_chunks((case,), (altered, *_roster(case)[1:]))


def test_refused_command_and_tail_are_disjoint_even_at_step_zero():
    case = _case()
    frozen = SyntheticTrace(
        case, "frozen", (ActionRequest("blocked", (_HIGH, _LOW), 0, True),), (), ()
    )
    ordinary = _row(case, "ordinary_adapter")
    request = ActionRequest("stop", (_LOW, _MID, _HIGH), 1, True)
    prefix = ContinuousTransition(0, (0.0,), _LOW, -0.75, (1.0,), False, False)
    proposed = SyntheticTrace(case, "proposed", (request,), (prefix,), (True,))
    first, second, third = reconcile_action_chunks((case,), (proposed, ordinary, frozen))
    assert [item.arm for item in (first, second, third)] == list(_ARMS)
    assert all(item.case == case for item in (first, second, third))
    assert (first.calls, first.issued, first.executed, first.unexecuted) == (1, 2, 0, 2)
    assert (first.refused, first.tail, first.violations, first.total_return) == (1, 1, 0, 0.0)
    assert first.terminated is first.truncated is False
    assert second.executed == 1 and second.terminated and not second.truncated
    assert (second.refused, second.tail, second.unexecuted) == (0, 0, 0)
    assert (third.calls, third.issued, third.executed, third.unexecuted) == (1, 3, 1, 2)
    assert (third.refused, third.tail, third.violations, third.total_return) == (1, 1, 1, -0.75)
    assert third.requests == (request,) and not third.terminated and not third.truncated


@pytest.mark.parametrize("terminated", [True, False])
def test_paid_prefix_crosses_requests_and_returns_in_plan_order(terminated):
    prior = _case()
    fresh = replace(prior, case_id="beta", role="synthetic_new", reset="reset_b")
    first = ActionRequest("one", (_LOW,), 1, False)
    last = ActionRequest("two", (_HIGH,) + (_MID,) * 15, 1, False)
    trace = SyntheticTrace(
        fresh,
        "proposed",
        (first, last),
        (
            ContinuousTransition(0, (0.0,), _LOW, 1.25, (0.5,), False, False),
            ContinuousTransition(1, (0.5,), _HIGH, -0.5, (1.0,), terminated, not terminated),
        ),
        (True, True),
    )
    traces = (*_roster(prior), *_roster(fresh)[:2], trace)
    receipts = reconcile_action_chunks((fresh, prior), traces[::-1])
    assert type(receipts) is tuple
    assert [(r.case.case_id, r.arm) for r in receipts] == [
        (case.case_id, arm) for case in (fresh, prior) for arm in _ARMS
    ]
    paid = receipts[2]
    assert (paid.calls, paid.issued, paid.executed, paid.unexecuted) == (2, 17, 2, 15)
    assert (paid.tail, paid.refused, paid.violations, paid.total_return) == (15, 0, 2, 0.75)
    assert paid.terminated is terminated and paid.truncated is (not terminated)
    assert paid.requests == (first, last)
    assert all(r.issued == r.executed + r.refused + r.tail for r in receipts)


@pytest.mark.parametrize(
    "change",
    [
        {"case_id": ""},
        {"task": " padded"},
        {"instruction": "é"},
        {"processor": "a" * 65},
        {"role": "train"},
        {"role": "final_test"},
    ],
)
def test_only_bounded_synthetic_provenance_is_admitted(change):
    with pytest.raises(ValueError):
        case = replace(_case(), **change)
        reconcile_action_chunks((case,), _roster(case))


@pytest.mark.parametrize(
    "fault", ["empty", "missing", "repeated", "unknown", "case", "alias", "reuse"]
)
def test_roster_refuses_missing_arms_duplicate_sources_and_reused_calls(fault):
    case = _case()
    original = _roster(case)
    message = "duplicate, unplanned or mismatched arm" if fault == "repeated" else None
    with pytest.raises(ValueError, match=message):
        if fault == "empty":
            reconcile_action_chunks((), ())
        elif fault == "missing":
            reconcile_action_chunks((case,), original[:-1])
        elif fault == "repeated":
            duplicate = replace(original[0], requests=(ActionRequest("other", (_LOW,), 1, False),))
            reconcile_action_chunks((case,), (original[0], duplicate, original[2]))
        elif fault == "unknown":
            _check_first(case, replace(original[0], arm="other"))
        elif fault == "reuse":
            _check_first(case, replace(original[0], requests=original[1].requests))
        else:
            # Same ID under another reset or same scenario under another ID.
            other = (
                replace(case, reset="reset_b") if fault == "case" else replace(case, case_id="beta")
            )
            reconcile_action_chunks((case, other), (*original, *_roster(other)))


@pytest.mark.parametrize(
    "change",
    [
        {"role": "synthetic_new"},
        {"task": "drop"},
        {"instruction": "different"},
        {"reset": "reset_b"},
        {"processor": "foreign"},
        {"controller": "other"},
        {"spec": ContinuousActionSpec(1, ("unit_x", "unit_b"), (-1.0, 0.0), (1.0, 1.0))},
    ],
)
def test_an_arm_cannot_substitute_its_case_even_when_the_identifier_matches(change):
    intended = _case()
    with pytest.raises(ValueError):
        _check_first(intended, _row(replace(intended, **change), "frozen"))


@pytest.mark.parametrize(
    "change",
    [
        {"request_id": "call\nname"},
        {"actions": ()},
        {"actions": (_LOW,) * 17},
        {"actions": [_LOW]},
        {"executed": True},
        {"executed": -1},
        {"executed": 2},
        {"refused": 0},
        {"refused": True},
    ],
)
def test_request_boundaries_do_not_coerce_counts_markers_or_containers(change):
    case = _case()
    trace = _row(case, "frozen")
    with pytest.raises(ValueError):
        altered = replace(trace.requests[0], **change)
        _check_first(case, replace(trace, requests=(altered,)))


@pytest.mark.parametrize(
    "tail",
    [
        (0.0,),
        (float("nan"), 0.0),
        (0.0, float("inf")),
        (False, 0.0),
        ((1 << 53) + 1, 0.0),
        (1.0000001, 0.0),
        (0.0, -0.1),
        [0.0, 0.0],
    ],
)
def test_unapplied_commands_must_obey_the_same_spec_as_the_applied_prefix(tail):
    case = _case()
    trace = _row(case, "frozen")
    with pytest.raises(ValueError):
        request = replace(trace.requests[0], actions=(_LOW, tail))
        _check_first(case, replace(trace, requests=(request,)))


@pytest.mark.parametrize(
    "fault",
    [
        "partial_middle",
        "retry",
        "wrong_prefix",
        "wrong_step",
        "broken_join",
        "early_stop",
        "no_outcome",
        "terminal_and_refusal",
    ],
)
def test_exact_prefix_and_physical_outcomes_span_request_boundaries(fault):
    case = _case()
    first = ActionRequest("first", (_LOW,), 1, False)
    last = ActionRequest("last", (_MID, _HIGH), 1, False)
    begin = ContinuousTransition(0, (1.0,), _LOW, -0.5, (2.0,), False, False)
    end = ContinuousTransition(1, (2.0,), _MID, 0.25, (3.0,), False, True)
    if fault == "partial_middle":
        first = replace(first, actions=(_LOW, _MID))
    elif fault == "retry":
        first = replace(first, actions=(_LOW, _HIGH), refused=True)
    elif fault == "wrong_prefix":
        end = replace(end, action=_HIGH)
    elif fault == "wrong_step":
        end = replace(end, step=0)
    elif fault == "broken_join":
        end = replace(end, observation=(2.000001,))
    elif fault == "early_stop":
        begin = replace(begin, terminated=True)
    elif fault == "no_outcome":
        end = replace(end, truncated=False)
    elif fault == "terminal_and_refusal":
        last = replace(last, refused=True)
    with pytest.raises(ValueError):
        trace = SyntheticTrace(case, "frozen", (first, last), (begin, end), (False, True))
        _check_first(case, trace)


@pytest.mark.parametrize("flags", [(), (1,)])
def test_each_executed_action_requires_one_exact_boolean_flag(flags):
    case = _case()
    with pytest.raises(ValueError):
        _check_first(case, replace(_row(case, "frozen"), violations=flags))


def test_refusal_cannot_erase_a_started_prefix():
    case = _case()
    request = ActionRequest("stopped", (_LOW, _MID), 1, True)
    with pytest.raises(ValueError):
        _check_first(case, SyntheticTrace(case, "frozen", (request,), (), ()))


def test_invalid_mutation_does_not_change_an_existing_receipt_or_admit_a_new_one():
    case = _case()
    traces = _roster(case)
    (original,) = traces[0].requests
    paid = reconcile_action_chunks((case,), traces)[0]
    object.__setattr__(original, "executed", True)
    assert paid.requests[0] is not original and type(paid.requests[0].executed) is int
    assert paid.requests[0].executed == paid.executed == 1
    with pytest.raises(ValueError):
        reconcile_action_chunks((case,), traces)

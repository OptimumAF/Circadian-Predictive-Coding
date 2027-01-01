"""Check request ordering around the last invented physical step."""

import pytest

from src.core.continuous_demonstration import ContinuousActionSpec, ContinuousTransition
from src.core.synthetic_action_chunks import (
    ActionRequest,
    SyntheticCase,
    SyntheticTrace,
    reconcile_action_chunks,
)


def _with_extra_request(*, terminated: bool, truncated: bool, refused: bool):
    spec = ContinuousActionSpec(1, ("axis",), (0.0,), (1.0,))
    case = SyntheticCase("one", "synthetic_prior", "move", "reset", "go", "map", "unit", spec)
    step = ContinuousTransition(0, (0.0,), (0.5,), 1.0, (1.0,), terminated, truncated)
    requests = (
        ActionRequest("first", ((0.5,),), 1, False),
        ActionRequest("next", ((0.25,), (0.75,)), 0, refused),
    )
    first = SyntheticTrace(case, "frozen", requests, (step,), (False,))
    controls = tuple(
        SyntheticTrace(case, arm, (ActionRequest(arm, ((0.5,),), 0, True),), (), ())
        for arm in ("ordinary_adapter", "proposed")
    )
    return reconcile_action_chunks((case,), (first, *controls))


@pytest.mark.parametrize(("terminated", "truncated"), [(True, False), (False, True)])
def test_cannot_issue_an_unused_request_after_completion(terminated: bool, truncated: bool):
    with pytest.raises(ValueError, match="zero executed steps require a first-command refusal"):
        _with_extra_request(terminated=terminated, truncated=truncated, refused=False)


def test_next_request_can_refuse_its_first_command_after_a_live_step():
    row = _with_extra_request(terminated=False, truncated=False, refused=True)[0]
    assert (row.calls, row.issued, row.executed, row.unexecuted) == (2, 3, 1, 2)
    assert (row.refused, row.tail) == (1, 1)
    assert not row.terminated and not row.truncated

"""Literal causal Push phase examples, without model or simulator work."""

import math
from typing import Any

import pytest

from src.core import push_cube_teacher as push
from src.core.cube_taskspace_state import (
    CubeTaskSpaceState,
    cube_taskspace_observation,
    cube_taskspace_spec,
)
from src.core.pick_cube_action_history import ActionHistoryState, advance_action_history


CLOSE = (0.0, 0.0, 0.0, -1.0)


def frame(tcp, *, goal=(0.4, 0.0, 0.02)):
    return CubeTaskSpaceState(False, tcp, (0.0, 0.0, 0.02), goal)


def history_after_closes(count):
    history = ActionHistoryState()
    for _ in range(count):
        history = advance_action_history(history, CLOSE)
    return history


def test_should_distinguish_identical_current_ts12_using_causal_prefixes():
    previous_history = history_after_closes(6)
    at_hover = frame((-0.06, 0.0, 0.12))
    offset = frame((-0.06, 0.04, 0.12))
    contact = frame((-0.06, 0.0, 0.035))
    left, _ = push.push_cube_phase_observation(
        at_hover, history=previous_history, previous_phase="align"
    )
    right, _ = push.push_cube_phase_observation(
        offset, history=previous_history, previous_phase="align"
    )
    assert (left, right) == ("descend", "align")

    current_history = advance_action_history(previous_history, (0.0, 0.0, -0.5, -1.0))
    left_phase, left_view = push.push_cube_phase_observation(
        contact, history=current_history, previous_phase=left
    )
    right_phase, right_view = push.push_cube_phase_observation(
        contact, history=current_history, previous_phase=right
    )

    assert left_view[:12] == right_view[:12] == cube_taskspace_observation(contact, current_history)
    assert (left_phase, right_phase) == ("push", "align")
    assert left_view[12:] == (0.0, 0.0, 0.0, 1.0, 0.0)
    assert right_view[12:] == (1.0, 0.0, 0.0, 0.0, 0.0)
    assert push.push_cube_phase_observation(
        contact, history=current_history, previous_phase="align"
    ) == (right_phase, right_view)


def test_should_use_actual_closing_count_and_never_request_teacher_commands(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("phase feature entered teacher command generation")

    monkeypatch.setattr(push.PushCubeTeacher, "decide", forbidden)
    monkeypatch.setattr(push, "_translation", forbidden)
    hover = frame((-0.06, 0.0, 0.12))
    five = history_after_closes(5)

    close, close_view = push.push_cube_phase_observation(
        hover, history=five, previous_phase="align"
    )
    six = advance_action_history(five, CLOSE)
    descend, descend_view = push.push_cube_phase_observation(
        hover, history=six, previous_phase=close
    )

    assert close == "close" and close_view[-5:] == (0.0, 1.0, 0.0, 0.0, 0.0)
    assert descend == "descend" and descend_view[-5:] == (0.0, 0.0, 1.0, 0.0, 0.0)
    assert five.closing_count == 5 and six.closing_count == 6


def test_should_preserve_exact_teacher_actions_through_phase_changes():
    teacher = push.PushCubeTeacher()
    previous = "align"
    cases = (
        (frame((0.0, 0.0, 0.0)), 0, "align", (-0.5, 0.0, 0.5, -1.0)),
        (frame((-0.06, 0.0, 0.12)), 5, "close", CLOSE),
        (frame((-0.06, 0.0, 0.12)), 6, "descend", (0.0, 0.0, -0.5, -1.0)),
        (frame((-0.06, 0.0, 0.035)), 6, "push", (0.5, 0.0, 0.0, -1.0)),
        (frame((-0.06, 0.0, 0.035), goal=(0.08, 0.0, 1.0)), 6, "hold", CLOSE),
        (frame((0.0, 0.0, 0.0)), 6, "align", (-0.5, 0.0, 0.5, -1.0)),
    )
    for state, count, expected, action in cases:
        history = history_after_closes(count)
        phase, values = push.push_cube_phase_observation(
            state, history=history, previous_phase=previous
        )
        decision = teacher.decide(state, history=history)
        assert phase == teacher.phase == decision.stage == expected
        assert decision.action == action
        assert values[:12] == cube_taskspace_observation(state, history)
        assert values[12:] == tuple(float(name == expected) for name in push.STAGES)
        previous = phase
    assert teacher.steps == len(cases)


def test_should_keep_action_contract_and_separate_phase_width_and_boundary():
    base, feature = cube_taskspace_spec(), push.push_cube_phase_spec()
    assert base.observation_dim == 12 and feature.observation_dim == 17
    assert feature.action_units == base.action_units
    assert feature.lower_bounds == base.lower_bounds and feature.upper_bounds == base.upper_bounds
    assert push.PHASE_OBSERVATION_DEFINITION == "push_cube_ts12_causal_phase_onehot5_v1"
    pose = (0.0, 0.0, 0.2)
    history = ActionHistoryState()
    edge, edge_view = push.push_cube_phase_observation(
        frame(pose, goal=(0.08, 0.0, 1.0)), history=history, previous_phase="align"
    )
    outside, _ = push.push_cube_phase_observation(
        frame(pose, goal=(math.nextafter(0.08, math.inf), 0.0, 1.0)),
        history=history,
        previous_phase="align",
    )
    assert edge == "hold" and edge_view[-5:] == (0.0, 0.0, 0.0, 0.0, 1.0)
    assert outside == "align"


@pytest.mark.parametrize("previous", ["success", None, True])
def test_should_refuse_an_invalid_previous_phase(previous):
    with pytest.raises(ValueError, match="exact known stage"):
        push.push_cube_phase_observation(
            frame((0.0, 0.0, 0.0)), history=ActionHistoryState(), previous_phase=previous
        )


@pytest.mark.parametrize("fault", ["state", "history", "overflow"])
def test_should_refuse_missing_or_unrepresentable_causal_inputs(fault):
    state: Any = frame((0.0, 0.0, 0.0))
    history: Any = ActionHistoryState()
    if fault == "state":
        state = object()
    elif fault == "history":
        object.__setattr__(history, "closing_count", 6)
    else:
        state = CubeTaskSpaceState(False, (0.0, 0.0, 0.0), (-1e308, 0.0, 0.0), (1e308, 0.0, 0.0))
    with pytest.raises(ValueError):
        push.push_cube_phase_observation(state, history=history, previous_phase="align")

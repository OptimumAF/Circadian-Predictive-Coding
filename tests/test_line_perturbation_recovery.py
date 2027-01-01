"""Invented deterministic policies exercise actual bounded LineNavigation behavior."""

from dataclasses import FrozenInstanceError

import pytest

from src.core.line_perturbation_recovery import compare_line_recovery


def _remember():
    direction = 0

    def act(observation):
        nonlocal direction
        if observation[1]:
            direction = int(observation[1] > 0)
        return direction

    return act


def _memoryless():
    # Walk away from the center, breaking ties to the right.
    return lambda observation: int(observation[0] >= 0)


def _after_detour(extra_commands):
    def factory():
        follow = _remember()
        commands = iter(extra_commands)

        def act(observation):
            toward = follow(observation)
            if observation[2]:
                return toward if next(commands, True) else 1 - toward
            return toward

        return act

    return factory


def test_remembered_cue_pays_exactly_two_extra_actions_for_one_reversal():
    cases = compare_line_recovery(_remember)
    assert [(case.goal, case.delay) for case in cases] == [(-2, 4), (-2, 6), (2, 4), (2, 6)]
    assert cases == compare_line_recovery(_remember)
    for case in cases:
        sign = case.goal / 2
        intent = int(sign > 0)
        prefix = ((0.0, sign, 0.0),) + ((0.0, 0.0, 0.0),) * case.delay
        assert case.clean.public == prefix + ((sign / 2, 0.0, sign / 2),)
        assert case.reversed_first.public == prefix + (
            (-sign / 2, 0.0, -sign / 2),
            (0.0, 0.0, sign / 2),
            (sign / 2, 0.0, sign / 2),
        )
        assert case.clean.success and case.reversed_first.success
        assert case.outcome == "recovered" and case.extra_steps == 2
        assert [m.executed for m in case.clean.moves] == [intent, intent]
        moves = case.reversed_first.moves
        assert [m.preferred for m in moves] == [intent] * 4
        assert [m.executed for m in moves] == [1 - intent, intent, intent, intent]
        assert [m.reward for m in moves] == [0.0, 0.0, 0.0, 1.0]
        assert [m.terminal for m in moves] == [False, False, False, True]
        assert all(not m.boundary_fallback for m in moves)
        assert moves[-1].position == sign
        with pytest.raises(FrozenInstanceError):
            setattr(moves[0], "preferred", 7)


def test_memoryless_comparator_preserves_failure_accidental_rescue_and_boundary_actions():
    left, _, right, _ = compare_line_recovery(_memoryless)
    assert not left.clean.success and left.reversed_first.success
    assert left.outcome == "clean_failure" and left.extra_steps is None
    assert right.clean.success and not right.reversed_first.success
    assert right.outcome == "action_limit" and right.extra_steps is None
    moves = right.reversed_first.moves
    assert len(moves) == 6 and not moves[-1].terminal
    assert [m.executed for m in moves] == [0, 0, 1, 0, 1, 0]
    assert moves[2].boundary_fallback and moves[2].preferred == 0


def test_center_seeking_timeout_consumes_exactly_the_bounded_replay_calls():
    ticks: list[list[tuple[float, float, float]]] = []

    def factory():
        ticks.append([])
        episode = ticks[-1]

        def act(obs):
            episode.append(obs)
            return int(obs[0] <= 0)

        return act

    cases = compare_line_recovery(factory)
    assert [len(episode) for episode in ticks] == ([10] * 4 + [12] * 4) * 2
    assert sum(map(len, ticks)) == 176
    for case in cases:
        assert case.outcome == "clean_failure"
        assert len(case.clean.moves) == len(case.reversed_first.moves) == 6
        assert not case.clean.success and not case.reversed_first.success


def test_reversal_helping_a_bad_first_decision_is_never_recovery():
    def factory():
        follow = _remember()
        return lambda obs: follow(obs) if obs[2] else 1 - follow(obs)

    for case in compare_line_recovery(factory):
        assert case.clean.success and case.reversed_first.success
        assert case.extra_steps == -2 and case.outcome == "wrong_initial_action"


def test_slow_correction_is_distinct_from_delayed_goal_and_timeout():
    for case in compare_line_recovery(_after_detour((False,))):
        assert case.reversed_first.success and case.outcome == "late_correction"
        assert case.reversed_first.moves[2].boundary_fallback is False
    for case in compare_line_recovery(_after_detour((True, False))):
        assert case.reversed_first.success and case.outcome == "excess_steps"
        assert case.extra_steps == 4 and len(case.reversed_first.moves) == 6


@pytest.mark.parametrize("action", [True, 0.0, -1, 2, None])
def test_bad_policy_output_is_refused_even_on_the_cue_tick(action):
    with pytest.raises(ValueError, match="native"):
        compare_line_recovery(lambda: lambda observation: action)


def test_reusing_a_stateful_callback_does_not_count_as_a_reset():
    reused = _remember()
    with pytest.raises(ValueError, match="fresh"):
        compare_line_recovery(lambda: reused)


def test_different_pre_intervention_intent_invalidates_a_pair():
    calls = iter((0, 1))

    def factory():
        choice = next(calls)
        return lambda obs: choice

    with pytest.raises(ValueError, match="initial"):
        compare_line_recovery(factory)


def test_identical_first_command_does_not_excuse_later_replay_drift():
    calls = iter((_remember, _remember, _memoryless, _memoryless))

    def factory():
        follow = next(calls)()
        return lambda obs: follow(obs) if obs[2] else 0

    with pytest.raises(ValueError, match="replay"):
        compare_line_recovery(factory)

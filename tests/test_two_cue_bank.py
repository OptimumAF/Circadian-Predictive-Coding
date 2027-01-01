"""Invented TRAIN boundaries and scripted receipts only. Each control calls the helper once."""

import pytest

from scripts.two_cue_bank import Ledger, run_bank


def unexpected(*args):
    pytest.fail("unexpected callback")


def charges(ledger):
    return (
        ledger.wake_calls,
        ledger.joint_calls,
        ledger.rows,
        ledger.resets,
        ledger.check_calls,
        ledger.responses,
    )


def test_same_cue_order_and_current_return_are_separate_from_initial_acquisition():
    ledger = Ledger()
    arrivals = {}
    events = []
    answers = {
        2: (False, True),
        4: (True, True, True, True),
        6: (True, False, True, True, True, True),
        8: (True, True, True, True, True, True),
    }
    a = (("A", "blue"), ("A", "red"))
    ab = (*a, ("B", "blue"), ("B", "red"))
    abc = (*ab, ("C", "blue"), ("C", "red"))
    rosters = {2: a, 4: ab, 6: abc, 8: abc}

    def fit(kind, episodes):
        assert type(episodes) is tuple
        events.append((kind, *(ep.episode_id for ep in episodes)))
        for ep in episodes:
            assert ep.role == "train" and ep.num_classes == 7
            assert len(ep.transitions) == 9
            initial = ep.transitions[0].observation
            assert len(initial) == 148
            assert initial[:3] == (0.2, -0.2 if ep.episode_id.endswith("-blue") else -1.0, -1.0)
            assert tuple(t.step for t in ep.transitions) == (0, 1, 2, 3, 4, 5, 6, 7, 8)
            assert tuple(t.terminal for t in ep.transitions) == (False,) * 8 + (True,)
            if kind == "wake":
                assert ep.episode_id not in arrivals
                arrivals[ep.episode_id] = ep
            else:
                original = arrivals[ep.episode_id]
                assert ep.context == original.context and ep.transitions == original.transitions

    def check(point, roster):
        events.append(("check", point))
        assert roster == rosters[point]
        return answers[point]

    points = run_bank(consent=True, fit=fit, check=check, ledger=ledger)
    assert events == [
        ("wake", "1-blue"),
        ("wake", "2-red"),
        ("check", 2),
        ("wake", "3-blue"),
        ("joint", "3-blue", "1-blue"),
        ("wake", "4-red"),
        ("joint", "4-red", "2-red"),
        ("check", 4),
        ("wake", "5-blue"),
        ("joint", "5-blue", "3-blue", "1-blue"),
        ("wake", "6-red"),
        ("joint", "6-red", "4-red", "2-red"),
        ("check", 6),
        ("wake", "7-blue"),
        ("joint", "7-blue", "5-blue", "3-blue"),
        ("wake", "8-red"),
        ("joint", "8-red", "6-red", "4-red"),
        ("check", 8),
    ]
    assert [ep.context for ep in arrivals.values()] == list("AABBCCAA")
    for first, last in (("1-blue", "7-blue"), ("2-red", "8-red")):
        assert arrivals[first].transitions == arrivals[last].transitions
    assert type(points) is tuple
    assert [(p.point, p.current, p.roster, p.successes) for p in points] == [
        (2, "A", a, answers[2]),
        (4, "B", ab, answers[4]),
        (6, "C", abc, answers[6]),
        (8, "A", abc, answers[8]),
    ]
    # Blue missed first A, so even a later A hit cannot qualify retention at B.
    # Red loses A at C. On return A is current and B and C are the old tasks.
    assert [p.simultaneous for p in points] == [
        (None, None),
        (None, True),
        (None, False),
        (True, True),
    ]
    assert [p.both for p in points] == [None, None, None, True]
    assert charges(ledger) == (8, 6, 216, 24, 4, 18)


def test_later_success_cannot_repair_a_missed_introduction():
    ledger = Ledger()
    answers = {
        2: (True, True),
        4: (True, True, False, True),
        6: (True, True, True, True, True, False),
        8: (True, True, True, True, True, True),
    }
    result = run_bank(
        consent=True, fit=lambda *_: None, check=lambda point, roster: answers[point], ledger=ledger
    )
    assert result[1].simultaneous == (False, True)
    assert result[1].both is False
    assert result[2].simultaneous == (None, False)
    assert result[2].both is None
    assert result[3].simultaneous == (None, None)
    assert result[3].both is None
    assert charges(ledger) == (8, 6, 216, 24, 4, 18)


@pytest.mark.parametrize("consent", [False, 1])
def test_require_explicit_consent_before_any_callback(consent):
    ledger = Ledger()
    with pytest.raises(ValueError, match="consent"):
        run_bank(consent=consent, fit=unexpected, check=unexpected, ledger=ledger)
    assert charges(ledger) == (0, 0, 0, 0, 0, 0)


def test_refuse_spent_ledger_without_resetting_work():
    ledger = Ledger(wake_calls=1, rows=9, resets=1)
    with pytest.raises(ValueError, match="ledger"):
        run_bank(consent=True, fit=unexpected, check=unexpected, ledger=ledger)
    assert charges(ledger) == (1, 0, 9, 1, 0, 0)


def test_invalid_first_return_keeps_one_paid_wake():
    ledger = Ledger()

    def refuse(kind, episodes):
        assert kind == "wake"
        assert charges(ledger) == (1, 0, 9, 1, 0, 0)
        return False

    with pytest.raises(ValueError, match="return None"):
        run_bank(consent=True, fit=refuse, check=unexpected, ledger=ledger)
    assert charges(ledger) == (1, 0, 9, 1, 0, 0)


def test_first_joint_exception_includes_both_episodes_and_stops():
    ledger = Ledger()
    problem = RuntimeError("scripted refusal")

    def fail_joint(kind, episodes):
        if kind == "joint":
            assert tuple(ep.episode_id for ep in episodes) == ("3-blue", "1-blue")
            assert charges(ledger) == (3, 1, 45, 5, 1, 2)
            raise problem

    with pytest.raises(RuntimeError) as caught:
        run_bank(consent=True, fit=fail_joint, check=lambda *_: (True, False), ledger=ledger)
    assert caught.value is problem
    assert charges(ledger) == (3, 1, 45, 5, 1, 2)


@pytest.mark.parametrize("invalid", [(True, True, True), (True, True, False, 1)])
def test_charge_the_requested_roster_before_rejecting_incomplete_or_inexact_responses(invalid):
    ledger = Ledger()

    def scripted(point, roster):
        if point == 2:
            return (True, True)
        assert point == 4 and len(roster) == 4
        assert charges(ledger) == (4, 2, 72, 8, 2, 6)
        return invalid

    with pytest.raises(ValueError, match="exact boolean"):
        run_bank(consent=True, fit=lambda *_: None, check=scripted, ledger=ledger)
    assert charges(ledger) == (4, 2, 72, 8, 2, 6)


def test_keep_the_attempt_if_the_first_checkpoint_raises():
    ledger = Ledger()
    problem = LookupError("scripted missing TRAIN response")

    def fail(point, roster):
        assert point == 2
        assert charges(ledger) == (2, 0, 18, 2, 1, 2)
        raise problem

    with pytest.raises(LookupError) as caught:
        run_bank(consent=True, fit=lambda *_: None, check=fail, ledger=ledger)
    assert caught.value is problem
    assert charges(ledger) == (2, 0, 18, 2, 1, 2)

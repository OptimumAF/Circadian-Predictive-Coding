"""Literal software declarations for delayed return accounting, without a learner."""

from dataclasses import FrozenInstanceError, replace
from typing import Any

import pytest

from src.core.demonstration_episode import DemonstrationTransition
from src.core.legal_policy_gradient import LegalPolicyGradientEpisode
from src.core.policy_gradient_episode import PolicyGradientEpisode
from src.core.recurrent_reward_windows import (
    CreditPlan,
    CreditWindow,
    verify_recurrent_reward_windows,
)

RELEASE = "literal-episode"
AFTER = ((0.125,), (0.25,), (-0.125,), (0.5,), (0.0,))
WEIGHTS = (0.0625,) * 5


def packet(
    rewards: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 1.0),
    *,
    ending: str = "terminal",
    role: str = "train",
) -> PolicyGradientEpisode:
    rows = tuple(
        DemonstrationTransition(
            t,
            (t / 16.0,),
            t % 2,
            reward,
            ((t if ending == "illegal_action" and t == len(rewards) - 1 else t + 1) / 16.0,),
            ending == "terminal" and t == len(rewards) - 1,
        )
        for t, reward in enumerate(rewards)
    )
    return PolicyGradientEpisode(RELEASE, "A", role, rows, ((0.5, 0.5),) * len(rows), ending, 2)


def declarations() -> tuple[CreditPlan, CreditPlan]:
    """Declare both arms explicitly. The only reward arrives in the one-row tail."""
    record = packet()
    full = CreditWindow(RELEASE, (0, 1, 2, 3, 4), "zero", (0.0,), AFTER, WEIGHTS, True)
    chunks = (
        CreditWindow(RELEASE, (0, 1), "zero", (0.0,), AFTER[:2], WEIGHTS[:2], False),
        CreditWindow(RELEASE, (2, 3), "detach", (0.25,), AFTER[2:4], WEIGHTS[2:4], False),
        CreditWindow(RELEASE, (4,), "detach", (0.5,), AFTER[4:], WEIGHTS[4:], True),
    )
    return CreditPlan(record, 0.5, (full,)), CreditPlan(record, 0.5, chunks)


def check(
    full: CreditPlan,
    truncated: CreditPlan,
    *,
    release_id: str = RELEASE,
    hidden_width: int = 1,
    unroll: int = 2,
):
    return verify_recurrent_reward_windows(
        full, truncated, release_id=release_id, hidden_width=hidden_width, unroll=unroll
    )


def test_late_reward_crosses_both_detaches_while_declared_backward_paths_stop():
    full, truncated = declarations()
    receipt = check(full, truncated)
    assert receipt.coefficients == (1 / 16,) * 5
    assert receipt.episode_id == RELEASE and receipt.context == "A"
    assert receipt.termination == "terminal" and receipt.discount == 0.5
    assert receipt.hidden_width == 1 and receipt.unroll == 2
    assert not receipt.legal_conditioning
    assert receipt.full.window_rows == (5,)
    assert receipt.truncated.window_rows == (2, 2, 1)
    for scope in (receipt.full, receipt.truncated):
        assert (scope.resets, scope.updates, scope.score_rows) == (1, 1, 5)
    assert receipt.full.detach_steps == ()
    assert receipt.truncated.detach_steps == (2, 4)
    assert receipt.full.reachable_state_score_pairs == 15
    assert receipt.truncated.reachable_state_score_pairs == 7
    assert receipt.full.later_reward_pairs_across_cuts == 0
    assert receipt.truncated.later_reward_pairs_across_cuts == 4
    with pytest.raises(FrozenInstanceError):
        setattr(receipt.full, "updates", 9)
    object.__setattr__(truncated.windows[-1], "coefficients", (-1.0,))
    object.__setattr__(truncated.packet, "context", "changed")
    assert receipt.coefficients == WEIGHTS and receipt.context == "A"


def test_integral_unroll_and_single_step_limits():
    full, _ = declarations()
    for width in (5, 16):
        comparison = check(full, full, unroll=width)
        assert comparison.full == comparison.truncated
    record = packet((0.0,) * 16)
    after = ((0.0,) * 32,) * 16
    complete = CreditWindow(RELEASE, tuple(range(16)), "zero", after[0], after, (0.0,) * 16, True)
    arm = CreditPlan(record, 1, (complete,))
    narrow = tuple(
        CreditWindow(
            RELEASE, (i,), "zero" if not i else "detach", after[0], (after[i],), (0.0,), i == 15
        )
        for i in range(16)
    )
    result = check(arm, replace(arm, windows=narrow), hidden_width=32, unroll=1)
    assert result.full.reachable_state_score_pairs == 136
    assert result.truncated.reachable_state_score_pairs == 16
    assert result.truncated.detach_steps == tuple(range(1, 16))
    assert result.truncated.later_reward_pairs_across_cuts == 0
    assert result.truncated.updates == 1


@pytest.mark.parametrize(
    ("ending", "gamma", "rewards", "expected", "crossings"),
    [
        ("terminal", 0, (0.5, 0.0, 0.0, 0.0, 1.0), (0.5, 0.0, 0.0, 0.0, 0.0), 0),
        ("truncated", 0.5, (1.0, -0.5, 0.0, 1.0, 0.0), (0.875, -0.125, 0.125, 0.125, 0.0), 2),
        ("illegal_action", 1, (0.0, 0.0, 1.0, -1.0, 0.0), (0.0, 0.0, 0.0, -1.0, 0.0), 4),
    ],
)
def test_episode_endings_and_signed_return_cancellation(
    ending, gamma, rewards, expected, crossings
):
    full, truncated = declarations()
    record = packet(rewards, ending=ending)

    def with_declared_weights(plan: CreditPlan) -> CreditPlan:
        return CreditPlan(
            record,
            gamma,
            tuple(
                replace(w, coefficients=tuple(expected[i] for i in w.steps)) for w in plan.windows
            ),
        )

    result = check(with_declared_weights(full), with_declared_weights(truncated))
    assert result.termination == ending and result.coefficients == expected
    assert result.truncated.later_reward_pairs_across_cuts == crossings


def test_legal_support_remains_part_of_the_pair_even_for_equal_conditional_probabilities():
    full, truncated = declarations()
    assert type(full.packet) is PolicyGradientEpisode
    restricted = replace(
        full.packet,
        behavior_probabilities=((1.0, 0.0), (0.0, 1.0), (1.0, 0.0), (0.0, 1.0), (1.0, 0.0)),
    )
    admitted = LegalPolicyGradientEpisode(
        restricted, ((0,), (1,), (0,), (1,), (0,)), ((0.5, 0.5),) * 5
    )
    legal = replace(full, packet=admitted)
    other = replace(truncated, packet=admitted)
    assert check(legal, other).legal_conditioning
    changed = replace(admitted, raw_probabilities=((0.25, 0.75),) * 5)
    for mismatched in (restricted, changed):
        with pytest.raises(ValueError, match="identical"):
            check(legal, replace(other, packet=mismatched))
    object.__setattr__(admitted, "legal_actions", ((1,),) * 5)
    with pytest.raises(ValueError, match="support"):
        check(legal, other)


def test_reject_per_window_returns_discount_restarts_and_per_window_averaging_even_in_both_arms():
    full, chunks = declarations()
    first, middle, tail = chunks.windows
    for changed in (
        replace(first, coefficients=(0.0, 0.0)),
        replace(middle, coefficients=(0.25, 0.25)),
        replace(tail, coefficients=(1.0,)),
        replace(first, coefficients=(0.03125, 0.03125)),
        replace(middle, coefficients=(0.0625, float("nan"))),
    ):
        altered = tuple(changed if w.steps == changed.steps else w for w in chunks.windows)
        with pytest.raises(ValueError, match="coefficients"):
            check(full, replace(chunks, windows=altered))
    wrong = replace(full.windows[0], coefficients=(0.125,) * 5)
    with pytest.raises(ValueError, match="coefficients"):
        check(
            replace(full, windows=(wrong,)),
            replace(chunks, windows=(replace(first, coefficients=(0.125,) * 2), middle, tail)),
        )


def test_refuse_duplicate_gapped_reordered_or_cross_episode_rows():
    full, chunks = declarations()
    first, middle, tail = chunks.windows
    for changed in (
        replace(middle, steps=(1, 2)),
        replace(middle, steps=(3, 2)),
        replace(middle, steps=(3, 4)),
        replace(middle, steps=(2,)),
        replace(middle, episode_id="another-episode"),
        replace(middle, hidden_after=()),
    ):
        with pytest.raises(ValueError):
            check(full, replace(chunks, windows=(first, changed, tail)))
    with pytest.raises(ValueError, match="step"):
        check(full, replace(chunks, windows=(replace(first, steps=(0, True)), middle, tail)))
    for schedule in ((), (first, middle), (first, middle, tail, tail)):
        with pytest.raises(ValueError, match="window count"):
            check(full, replace(chunks, windows=schedule))
    with pytest.raises(ValueError, match="window count"):
        check(chunks, chunks)


def test_zero_reset_each_episode_and_only_detached_carry_within_it():
    full, chunks = declarations()
    first, middle, tail = chunks.windows
    integer_flag: Any = 1
    for changed in (
        replace(first, hidden_before=(0.5,)),
        replace(first, entry="detach"),
        replace(middle, hidden_before=(0.0,)),
        replace(middle, entry="zero"),
        replace(middle, hidden_before=(0.2500000001,)),
        replace(middle, update_after=True),
        replace(tail, update_after=False),
        replace(tail, update_after=integer_flag),
    ):
        with pytest.raises(ValueError):
            check(
                full,
                replace(
                    chunks,
                    windows=tuple(
                        changed if w.steps == changed.steps else w for w in chunks.windows
                    ),
                ),
            )
    # Equal numbers across the cut still require an explicit graph-cut declaration.
    zero_carry = replace(first, hidden_after=(AFTER[0], (0.0,)))
    with pytest.raises(ValueError, match="carry"):
        check(
            full,
            replace(
                chunks,
                windows=(zero_carry, replace(middle, entry="zero", hidden_before=(0.0,)), tail),
            ),
        )


def test_forward_drift_inside_a_window_and_nonfinite_or_ragged_values_are_refused():
    full, chunks = declarations()
    first, middle, tail = chunks.windows
    for value in ((0.75,), (float("inf"),), (-1.1,), (0.0, 1.0), (False,), (float("nan"),)):
        with pytest.raises(ValueError):
            check(
                full,
                replace(
                    chunks, windows=(replace(first, hidden_after=(value, AFTER[1])), middle, tail)
                ),
            )


@pytest.mark.parametrize("role", ("final_test", "probe_train", "probe_test"))
def test_only_literal_training_records_are_admitted(role):
    full, truncated = declarations()
    foreign = replace(full, packet=packet(role=role))
    with pytest.raises(ValueError, match="TRAIN"):
        check(foreign, truncated)
    with pytest.raises(ValueError, match="TRAIN"):
        check(full, foreign)


def test_revalidate_both_objects_and_bind_more_than_the_episode_name():
    full, truncated = declarations()
    assert type(full.packet) is PolicyGradientEpisode
    for alternative in (
        replace(full.packet, context="B"),
        replace(full.packet, behavior_probabilities=((0.25, 0.75),) * 5),
        replace(
            full.packet,
            transitions=(
                replace(full.packet.transitions[0], action=1),
                *full.packet.transitions[1:],
            ),
        ),
        packet((0.0, 0.0, 0.0, 0.0, -1.0)),
        packet(ending="truncated"),
    ):
        with pytest.raises(ValueError, match="identical"):
            check(full, replace(truncated, packet=alternative))
    object.__setattr__(full.packet.transitions[1], "step", 0)
    with pytest.raises(ValueError, match="consecutive"):
        check(full, truncated)
    with pytest.raises(ValueError, match="consecutive"):
        check(CreditPlan(packet(), 0.5, full.windows), truncated)


@pytest.mark.parametrize(
    "bad",
    [
        dict(unroll=0),
        dict(unroll=True),
        dict(unroll=17),
        dict(hidden_width=0),
        dict(hidden_width=33),
        dict(hidden_width=1.0),
        dict(release_id="other-record"),
        dict(release_id=True),
    ],
)
def test_geometry_and_release_refuse_aliases(bad):
    with pytest.raises(ValueError):
        check(*declarations(), **bad)


@pytest.mark.parametrize("discount", (True, float("inf"), float("nan"), -0.1, 1.1))
def test_refuse_invalid_or_mismatched_discount_and_changed_reduction(discount):
    full, truncated = declarations()
    with pytest.raises(ValueError, match="discount"):
        check(replace(full, discount=discount), truncated)
    with pytest.raises(ValueError, match="identical"):
        check(full, replace(truncated, discount=0.75))
    wrong: Any = "mean"
    with pytest.raises(ValueError, match="sum"):
        check(full, replace(truncated, reduction=wrong))

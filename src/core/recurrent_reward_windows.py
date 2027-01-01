"""Check declared full and truncated credit on one complete reward trajectory.

Inputs are existing TRAIN reward records and literal forward/credit declarations.
The result counts the declared work and potential dependency paths. This module
cannot observe a computation graph, prove provenance, release a packet or train.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from src.core.legal_policy_gradient import (
    LegalPolicyGradientEpisode,
    copy_legal_policy_gradient_episode,
)
from src.core.policy_gradient_episode import (
    PolicyGradientEpisode,
    copy_policy_gradient_episode,
    policy_gradient_weights,
)

RewardPacket = PolicyGradientEpisode | LegalPolicyGradientEpisode
Hidden = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class CreditWindow:
    """Ordered score rows and numeric hidden states before and after each input."""

    episode_id: str
    steps: tuple[int, ...]
    entry: Literal["zero", "detach"]
    hidden_before: Hidden
    hidden_after: tuple[Hidden, ...]
    coefficients: tuple[float, ...]
    update_after: bool


@dataclass(frozen=True, slots=True)
class CreditPlan:
    """One episode, one negative sum over weighted log probabilities, one update."""

    packet: RewardPacket
    discount: float
    windows: tuple[CreditWindow, ...]
    reduction: Literal["sum"] = "sum"


@dataclass(frozen=True, slots=True)
class CreditScope:
    """Counts describe a declared schedule, without measuring native work."""

    window_rows: tuple[int, ...]
    score_rows: int
    resets: int
    detach_steps: tuple[int, ...]
    updates: int
    reachable_state_score_pairs: int
    later_reward_pairs_across_cuts: int


@dataclass(frozen=True, slots=True)
class MatchedCredit:
    """Detached accounting for one pair of validated software declarations."""

    episode_id: str
    context: str
    termination: str
    legal_conditioning: bool
    discount: float
    hidden_width: int
    unroll: int
    coefficients: tuple[float, ...]
    full: CreditScope
    truncated: CreditScope


def _admit(plan: CreditPlan) -> tuple[RewardPacket, PolicyGradientEpisode]:
    if type(plan) is not CreditPlan:
        raise ValueError("expected an exact recurrent credit plan")
    if type(plan.reduction) is not str or plan.reduction != "sum":
        raise ValueError("all episode scores must use the original sum reduction")
    packet: RewardPacket
    if type(plan.packet) is LegalPolicyGradientEpisode:
        packet = copy_legal_policy_gradient_episode(plan.packet)
        episode = packet.episode
    elif type(plan.packet) is PolicyGradientEpisode:
        packet = episode = copy_policy_gradient_episode(plan.packet)
    else:
        raise ValueError("expected a raw or legal-conditioned policy trajectory")
    if episode.role != "train":
        raise ValueError("recurrent credit comparisons require TRAIN episodes")
    if type(plan.discount) not in (int, float) or not 0 <= plan.discount <= 1:
        raise ValueError("expected a finite native discount in [0, 1]")
    return packet, episode


def _hidden(values: Hidden, width: int) -> Hidden:
    if (
        type(values) is not tuple
        or len(values) != width
        or any(type(x) is not float or not isfinite(x) or abs(x) > 1 for x in values)
    ):
        raise ValueError("expected a fixed-width finite tanh activation tuple")
    return values


def _validate_window(
    window: CreditWindow,
    episode_id: str,
    steps: tuple[int, ...],
    prior: Hidden,
    weights: tuple[float, ...],
    final: bool,
) -> None:
    if (
        type(window) is not CreditWindow
        or type(window.episode_id) is not str
        or window.episode_id != episode_id
    ):
        raise ValueError("window does not identify the released episode")
    if (
        type(window.steps) is not tuple
        or len(window.steps) != len(steps)
        or any(type(step) is not int for step in window.steps)
        or window.steps != steps
    ):
        raise ValueError("each episode step must occur once and in the declared window")
    entry = "zero" if steps[0] == 0 else "detach"
    if (
        type(window.entry) is not str
        or window.entry != entry
        or _hidden(window.hidden_before, len(prior)) != prior
    ):
        raise ValueError("expected a zero episode reset or exact detached hidden carry")
    if type(window.hidden_after) is not tuple or len(window.hidden_after) != len(steps):
        raise ValueError("each score requires a declared forward state")
    if (
        type(window.coefficients) is not tuple
        or len(window.coefficients) != len(steps)
        or any(type(w) is not float or not isfinite(w) for w in window.coefficients)
        or window.coefficients != weights
    ):
        raise ValueError("coefficients must preserve the complete episode's reward-to-go")
    if window.update_after is not final:
        raise ValueError("declare just one update after the last episode row")


def _check_schedule(
    plan: CreditPlan,
    episode: PolicyGradientEpisode,
    weights: tuple[float, ...],
    width: int,
    span: int,
) -> tuple[CreditScope, tuple[Hidden, ...]]:
    rows = len(weights)
    if type(plan.windows) is not tuple or len(plan.windows) != (rows + span - 1) // span:
        raise ValueError("window count must cover exactly one complete episode")
    states: list[Hidden] = []
    cuts = []
    lengths = []
    later_pairs = 0
    for start, window in zip(range(0, rows, span), plan.windows, strict=True):
        stop = min(start + span, rows)
        _validate_window(
            window,
            episode.episode_id,
            tuple(range(start, stop)),
            states[-1] if states else (0.0,) * width,
            weights[start:stop],
            stop == rows,
        )
        states.extend(_hidden(value, width) for value in window.hidden_after)
        lengths.append(stop - start)
        if start:
            cuts.append(start)
        # Count one earlier score/later nonzero reward pair even if several cuts separate them.
        if plan.discount > 0:
            later_pairs += (stop - start) * sum(
                row.reward != 0 for row in episode.transitions[stop:]
            )
    return CreditScope(
        window_rows=tuple(lengths),
        score_rows=len(states),
        resets=1,
        detach_steps=tuple(cuts),
        updates=1,
        reachable_state_score_pairs=sum(n * (n + 1) // 2 for n in lengths),
        later_reward_pairs_across_cuts=later_pairs,
    ), tuple(states)


def verify_recurrent_reward_windows(
    full: CreditPlan,
    truncated: CreditPlan,
    *,
    release_id: str,
    hidden_width: int,
    unroll: int,
) -> MatchedCredit:
    """Require equal data, forward states and returns under two declared backward horizons."""
    if type(hidden_width) is not int or not 1 <= hidden_width <= 32:
        raise ValueError("hidden_width must be a native integer in 1..32")
    if type(unroll) is not int or not 1 <= unroll <= 16:
        raise ValueError("unroll must be a native integer in 1..16")
    packet, episode = _admit(full)
    other, _ = _admit(truncated)
    if type(release_id) is not str or release_id != episode.episode_id:
        raise ValueError("expected the matching episode release ID")
    if packet != other or full.discount != truncated.discount:
        raise ValueError("paired plans must use the identical reward packet and discount")

    # Why: cutting the recurrent gradient path must not restart the score clock or returns.
    weights = policy_gradient_weights(episode, full.discount)
    reference, states = _check_schedule(full, episode, weights, hidden_width, len(weights))
    control, marked = _check_schedule(truncated, episode, weights, hidden_width, unroll)
    if states != marked:
        raise ValueError("truncation must preserve every declared forward state")
    return MatchedCredit(
        episode_id=episode.episode_id,
        context=episode.context,
        termination=episode.termination,
        legal_conditioning=type(packet) is LegalPolicyGradientEpisode,
        discount=float(full.discount),
        hidden_width=hidden_width,
        unroll=unroll,
        coefficients=weights,
        full=reference,
        truncated=control,
    )

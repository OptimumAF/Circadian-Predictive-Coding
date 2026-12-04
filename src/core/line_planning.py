"""Two-step planning over a fitted public-coordinate transition model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.core.line_dynamics import Observation

HORIZON = 2
GOAL_TOLERANCE = 1e-9


@dataclass(frozen=True)
class LinePlan:
    actions: tuple[int, ...]
    states: tuple[Observation, ...]


def _reached(state: Observation) -> bool:
    return abs(state[0] - state[1]) <= GOAL_TOLERANCE


def _legal_imagined_actions(state: Observation) -> tuple[int, ...]:
    position, _ = state
    return tuple(
        a
        for a, direction in ((0, -0.5), (1, 0.5))
        if -1.0 - GOAL_TOLERANCE <= position + direction <= 1.0 + GOAL_TOLERANCE
    )


def _valid_prediction(state: Observation, goal: float) -> bool:
    position, predicted_goal = state
    return (
        isfinite(position)
        and abs(position) <= 1.0 + 1e-12
        and isfinite(predicted_goal)
        and abs(predicted_goal - goal) <= GOAL_TOLERANCE
    )


def choose_line_plan(
    state: Observation,
    legal_actions: tuple[int, ...],
    predict: Callable[[Observation, int], Observation],
    work: dict[str, int],
    *,
    imagined_actions: Callable[[Observation], tuple[int, ...]] = _legal_imagined_actions,
) -> LinePlan | None:
    """Search with model outputs only, using the physical action set at the root."""
    frontier = [LinePlan((), (state,))]
    leaves = []
    for depth in range(HORIZON):
        next_frontier = []
        for plan in frontier:
            current = plan.states[-1]
            actions = legal_actions if depth == 0 else imagined_actions(current)
            for action in actions:
                predicted = predict(current, action)
                if not _valid_prediction(predicted, state[1]):
                    work["imagined_nodes_refused"] += 1
                    continue
                successor = LinePlan((*plan.actions, action), (*plan.states, predicted))
                if _reached(predicted) or depth + 1 == HORIZON:
                    leaves.append(successor)
                else:
                    next_frontier.append(successor)
            if depth and not actions:
                leaves.append(plan)
        frontier = next_frontier
    if not leaves:
        return None
    return min(
        leaves,
        key=lambda plan: (
            round(abs(plan.states[-1][0] - state[1]), 12),
            len(plan.actions),
            plan.actions,
        ),
    )

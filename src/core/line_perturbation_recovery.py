"""Pair a clean line episode with one reversed actuator command and replay both.

A trusted factory supplies a fresh deterministic callable for each episode.
It sees only (normalized position, one-shot cue, actual displacement). Results
retain both trajectories, including unsuccessful or assisted behavior. This
software gate neither fits a controller nor certifies transfer or biological fidelity.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from src.core.line_navigation import LineNavigation

Observation = tuple[float, float, float]
Policy = Callable[[Observation], int]
ACTION_LIMIT = 6


@dataclass(frozen=True)
class RecoveryMove:
    preferred: int
    executed: int
    boundary_fallback: bool
    position: float
    reward: float
    terminal: bool


@dataclass(frozen=True)
class RecoveryEpisode:
    """Consumed observations include the cue and delay. Moves start after the delay."""

    public: tuple[Observation, ...]
    moves: tuple[RecoveryMove, ...]

    @property
    def success(self) -> bool:
        return self.moves[-1].terminal


@dataclass(frozen=True)
class RecoveryCase:
    """The goal and branch labels belong to the scorer, never to the policy."""

    goal: int
    delay: int
    clean: RecoveryEpisode
    reversed_first: RecoveryEpisode

    @property
    def extra_steps(self) -> int | None:
        if not (self.clean.success and self.reversed_first.success):
            return None
        return len(self.reversed_first.moves) - len(self.clean.moves)

    @property
    def outcome(
        self,
    ) -> Literal[
        "clean_failure",
        "wrong_initial_action",
        "action_limit",
        "late_correction",
        "excess_steps",
        "recovered",
    ]:
        if not self.clean.success:
            return "clean_failure"
        toward = int(self.goal > 0)
        if self.clean.moves[0].preferred != toward:
            return "wrong_initial_action"
        if not self.reversed_first.success:
            return "action_limit"
        # After the center reversal the agent is one cell from center. Both
        # commands are legal there, so returning must be a voluntary correction.
        correction = self.reversed_first.moves[1]
        if correction.boundary_fallback or correction.preferred != toward:
            return "late_correction"
        if len(self.reversed_first.moves) > len(self.clean.moves) + 2:
            return "excess_steps"
        return "recovered"


def _command(policy: Policy, observation: Observation) -> int:
    command = policy(observation)
    if type(command) is not int or command not in (0, 1):
        raise ValueError("expected a native integer command 0 or 1 on every tick")
    return command


def _episode(policy: Policy, goal: int, delay: int, *, reverse: bool) -> RecoveryEpisode:
    env = LineNavigation(0, goal)
    public = [(0.0, goal / 2, 0.0)] + [(0.0, 0.0, 0.0)] * delay
    for observation in public[:-1]:
        _command(policy, observation)
    preferred = _command(policy, public[-1])

    moves: list[RecoveryMove] = []
    for index in range(ACTION_LIMIT):
        legal = env.legal_actions
        fallback = preferred not in legal
        executed = legal[0] if fallback else preferred
        if reverse and index == 0:
            executed = 1 - preferred
        previous = env.observation[0]
        step = env.step(executed)
        position = step.observation[0]
        moves.append(
            RecoveryMove(preferred, executed, fallback, position, step.reward, step.terminal)
        )
        if step.terminal or index + 1 == ACTION_LIMIT:
            break
        feedback = (position, 0.0, position - previous)
        public.append(feedback)
        preferred = _command(policy, feedback)
    return RecoveryEpisode(tuple(public), tuple(moves))


def compare_line_recovery(make_policy: Callable[[], Policy]) -> tuple[RecoveryCase, ...]:
    """Check four endpoint/delay pairs twice, returning one exact replay per pair.

    Each factory call must create an independent policy with the same initial
    state. A clean/reversed intent mismatch or replay drift invalidates the gate.
    No more than 16 episodes, 96 simulator moves or 176 policy calls are used.
    """
    policies: list[Policy] = []

    def fresh() -> Policy:
        policy = make_policy()
        if not callable(policy) or any(policy is previous for previous in policies):
            raise ValueError("factory must supply a fresh callable for each episode")
        policies.append(policy)
        return policy

    cases: list[RecoveryCase] = []
    for goal in (-2, 2):
        for delay in (4, 6):
            clean = _episode(fresh(), goal, delay, reverse=False)
            disturbed = _episode(fresh(), goal, delay, reverse=True)
            if clean.moves[0].preferred != disturbed.moves[0].preferred:
                raise ValueError("initial command differs before the actuator reversal")
            # Replay in opposite branch order to expose dependence on prior episodes.
            disturbed_replay = _episode(fresh(), goal, delay, reverse=True)
            clean_replay = _episode(fresh(), goal, delay, reverse=False)
            if disturbed != disturbed_replay or clean != clean_replay:
                raise ValueError("line recovery replay differs from the recorded trajectory")
            cases.append(RecoveryCase(goal, delay, clean, disturbed))
    return tuple(cases)

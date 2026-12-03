"""Closed-fist PushCube supervision and a causal physical phase observation.

Inputs are observed world positions/grasp and actual executed command history.
The teacher returns a stage and normalized action. The optional observation adds
phase indicators to TS12. Neither path queries a simulator, advances executed
history, fits a learner, inspects reward or certifies success.
"""

from dataclasses import dataclass, replace
import math

from src.core.continuous_demonstration import ContinuousActionSpec, _vector
from src.core.cube_taskspace_state import (
    CubeTaskSpaceState,
    copy_cube_taskspace_state,
    cube_taskspace_observation,
    cube_taskspace_spec,
)
from src.core.pick_cube_action_history import ActionHistoryState, validate_action_history_state

DEFINITION = "push_cube_closed_fist_xy_v1"
PHASE_OBSERVATION_DEFINITION = "push_cube_ts12_causal_phase_onehot5_v1"
STAGES = ("align", "close", "descend", "push", "hold")


@dataclass(frozen=True)
class PushCubeDecision:
    stage: str
    action: tuple[float, ...]

    def __post_init__(self) -> None:
        action = _vector(self.action, "PushCube teacher command", 4)
        if (
            type(self.stage) is not str
            or self.stage not in STAGES
            or len(action) != 4
            or any(not -0.5 <= value <= 0.5 for value in action[:3])
            or action[3] != -1.0
            or (self.stage in ("close", "hold") and action[:3] != (0.0, 0.0, 0.0))
        ):
            raise ValueError(
                "PushCube decision requires a known stage and bounded closed-fist command"
            )
        object.__setattr__(self, "action", action)


def _finite(values: tuple[float, ...]) -> tuple[float, ...]:
    if not all(math.isfinite(value) for value in values):
        raise ValueError("PushCube teacher geometry arithmetic is not finite")
    return values


def _difference(first: tuple[float, ...], second: tuple[float, ...]) -> tuple[float, ...]:
    return _finite(tuple(a - b for a, b in zip(first, second, strict=True)))


def _near(first: tuple[float, ...], second: tuple[float, ...], tolerance: float) -> bool:
    return max(abs(value) for value in _difference(first, second)) <= tolerance


def _translation(target: tuple[float, ...], tcp: tuple[float, ...]) -> tuple[float, ...]:
    scaled = _finite(tuple(value / 0.1 for value in _difference(target, tcp)))
    # Why: reject overflow before clipping; a bounded command must not hide an
    # unrepresentable geometry calculation.
    return tuple(max(-0.5, min(0.5, value)) for value in scaled)


def _approach_phase(
    state: CubeTaskSpaceState, history: ActionHistoryState, hover: tuple[float, ...]
) -> str:
    if not _near(state.tcp_position, hover, 0.01):
        return "align"
    return "close" if history.closing_count < 6 else "descend"


def _recover_push(
    state: CubeTaskSpaceState, direction: tuple[float, ...], contact: tuple[float, ...]
) -> bool:
    offset = _difference(state.tcp_position, state.object_position)
    projection, perpendicular, height = _finite(
        (
            offset[0] * direction[0] + offset[1] * direction[1],
            offset[0] * direction[1] - offset[1] * direction[0],
            state.tcp_position[2] - contact[2],
        )
    )
    return not -0.10 <= projection <= 0.025 or abs(perpendicular) > 0.03 or abs(height) > 0.025


def _next_phase(
    state: CubeTaskSpaceState,
    history: ActionHistoryState,
    previous: str,
    direction: tuple[float, ...],
    hover: tuple[float, ...],
    contact: tuple[float, ...],
) -> str:
    if previous == "hold":
        return "align"
    if previous in ("align", "close") or history.closing_count < 6:
        # Closed-fist readiness is evidence about executed commands, never a
        # counter of labels that this teacher happened to return.
        return _approach_phase(state, history, hover)
    if previous == "descend":
        if not _near(state.tcp_position[:2], contact[:2], 0.015):
            return "align"
        return "push" if _near(state.tcp_position, contact, 0.01) else "descend"
    return "align" if _recover_push(state, direction, contact) else "push"


def _phase_target(
    state: CubeTaskSpaceState, history: ActionHistoryState, previous: str
) -> tuple[str, tuple[float, ...] | None]:
    dx, dy = _difference(state.goal_position[:2], state.object_position[:2])
    rho = _finite((math.hypot(dx, dy),))[0]
    if rho <= 0.08:
        # The horizontal hold margin is separate from the SDK success predicate.
        return "hold", None

    direction = _finite((dx / rho, dy / rho))
    behind = _finite(
        (
            state.object_position[0] - 0.06 * direction[0],
            state.object_position[1] - 0.06 * direction[1],
        )
    )
    hover = _finite((*behind, state.object_position[2] + 0.10))
    contact = _finite((*behind, state.object_position[2] + 0.015))
    phase = _next_phase(state, history, previous, direction, hover, contact)
    if phase == "close":
        return phase, None
    if phase == "align":
        return phase, hover
    if phase == "descend":
        return phase, contact
    return phase, (*state.goal_position[:2], contact[2])


def push_cube_phase_observation(
    state: CubeTaskSpaceState, *, history: ActionHistoryState, previous_phase: str
) -> tuple[str, tuple[float, ...]]:
    """Return current phase and TS12 followed by align/close/descend/push/hold.

    Start each trajectory with previous_phase="align" and carry the returned
    phase to its next observation, after advancing history from the actual
    executed command. Phase is derived from this prefix without teacher commands.
    """
    if type(previous_phase) is not str or previous_phase not in STAGES:
        raise ValueError("previous Push phase must be an exact known stage")
    owned = copy_cube_taskspace_state(state)
    prior = validate_action_history_state(history)
    phase, _ = _phase_target(owned, prior, previous_phase)
    base = cube_taskspace_observation(owned, prior)
    return phase, (*base, *(float(stage == phase) for stage in STAGES))


def push_cube_phase_spec() -> ContinuousActionSpec:
    """Use a distinct input width with the existing physical action contract."""
    base = cube_taskspace_spec()
    return replace(base, observation_dim=base.observation_dim + len(STAGES))


class PushCubeTeacher:
    """At most 50 validated decisions, with only a step count and current phase."""

    def __init__(self) -> None:
        self._steps = 0
        self._phase = "align"

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def phase(self) -> str:
        return self._phase

    def decide(self, state: CubeTaskSpaceState, *, history: ActionHistoryState) -> PushCubeDecision:
        if (
            type(self._steps) is not int
            or not 0 <= self._steps < 50
            or type(self._phase) is not str
            or self._phase not in STAGES
        ):
            raise ValueError(
                "PushCube teacher state is invalid or its 50-decision horizon is complete"
            )
        owned = copy_cube_taskspace_state(state)
        prior = validate_action_history_state(history)
        stage, target = _phase_target(owned, prior, self._phase)
        action = (
            (0.0, 0.0, 0.0, -1.0)
            if target is None
            else (*_translation(target, owned.tcp_position), -1.0)
        )
        decision = PushCubeDecision(stage, action)
        # Compute/revalidate everything before committing: invalid state or
        # arithmetic consumes neither a decision nor a phase transition.
        self._phase = stage
        self._steps += 1
        return decision

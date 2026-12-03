"""Opt-in held-cube XYZ bound for the default executed TS12 controller.

Consumes the same current TS12 features and normalized action as the frozen
policy. Returns a bounded request for the existing float32 control boundary.
No simulation, policy query, training or claim about physical displacement.
"""

import numpy as np

from src.core.continuous_demonstration import _vector


DEFINITION = "pick_cube_held_goal_axis_bound_v1"


def _bound_axis(request: float, goal: float) -> float:
    clipped = max(min(0.0, goal), min(max(0.0, goal), request))
    with np.errstate(under="ignore"):
        native = np.float32(clipped)
        # The nearest float32 can land beyond the goal even when the double fits.
        if abs(float(native)) > abs(goal):
            native = np.nextafter(native, np.float32(0.0))
            return float(native)
    return clipped


def bound_held_cube_translation(
    features: tuple[float, ...], action: tuple[float, ...]
) -> tuple[float, ...]:
    """Keep requested XYZ between zero and the scaled goal error while grasped."""
    observed = _vector(features, "held-cube TS12 features", 12)
    proposed = _vector(action, "held-cube proposed action", 4)
    if len(observed) != 12 or observed[0] not in (0.0, 1.0):
        raise ValueError("held-cube bound requires exact TS12 with an official grasp flag")
    if len(proposed) != 4 or any(abs(axis) > 1.0 for axis in proposed):
        raise ValueError("held-cube bound requires a normalized four-axis action")
    if observed[0] == 0.0:
        return proposed
    # The admitted TS12 recipe uses aligned world/root axes and the same
    # 0.1 m scale as the normalized controller. Use the current held error.
    translation = tuple(
        _bound_axis(request, goal)
        for request, goal in zip(proposed[:3], observed[4:7], strict=True)
    )
    return (*translation, proposed[3])

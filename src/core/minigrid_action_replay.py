"""Check complete #705 action lists and return canonical post-action traces.

The fixed open rooms share one geometry up to rotation. Replay uses their public
layout declarations and native action numbers without observations, a simulator,
a policy, or access to a report.
"""

from dataclasses import dataclass
from typing import Any

from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    predefined_distinct_probe_layouts,
    predefined_layouts,
    predefined_probe_layouts,
)

_ROOMS = {
    room.context: room
    for room in (
        *predefined_layouts(),
        *predefined_probe_layouts(),
        *predefined_distinct_probe_layouts(),
    )
    if room.context in ("A", "B", "C_train", "E-blue", "E-red", "F-blue", "F-red")
}
_ACTIONS = ("left", "right", "forward", "pickup", "drop", "toggle", "done")
_DIRECTIONS = ("east", "south", "west", "north")
_OFFSETS = ((1, 0), (0, 1), (-1, 0), (0, -1))
_Cell = tuple[int, int]


@dataclass
class _Room:
    position: _Cell
    keys: dict[_Cell, str]
    door: _Cell
    goal: _Cell
    cue: str
    direction: int = 3
    carrying: str | None = None
    door_state: str = "locked"

    def empty(self, cell: _Cell) -> bool:
        x, y = cell
        # The initial cue vanishes before the first action. Its square is floor.
        return 1 <= x <= 5 and 2 <= y <= 5 and cell not in self.keys

    def apply(self, action: str, step: int, limit: int) -> float:
        """Only reaching the goal or trying a wrong key yields nonzero reward."""
        dx, dy = _OFFSETS[self.direction]
        front = (self.position[0] + dx, self.position[1] + dy)
        if action == "left":
            self.direction = (self.direction - 1) % 4
        elif action == "right":
            self.direction = (self.direction + 1) % 4
        elif action == "forward":
            if front == self.goal:
                self.position = front
                return 1 - 0.9 * (step / limit)
            if self.empty(front) or (front == self.door and self.door_state == "open"):
                self.position = front
        elif action == "pickup" and self.carrying is None:
            self.carrying = self.keys.pop(front, None)
        elif action == "drop" and self.carrying is not None and self.empty(front):
            self.keys[front] = self.carrying
            self.carrying = None
        elif action == "toggle" and front == self.door:
            if self.door_state != "locked":
                self.door_state = "closed" if self.door_state == "open" else "open"
            elif self.carrying == self.cue:
                self.door_state = "open"
            elif self.carrying is not None:
                return -1.0
        return 0.0


def _initial_room(layout: MiniGridKeyDoorLayout, cue: str) -> _Room:
    center = layout.center_column
    left, right = ("red", "blue") if layout.swap_keys else ("blue", "red")
    return _Room(
        position=(center, layout.start_row),
        keys={(center - 1, layout.branch_row): left, (center + 1, layout.branch_row): right},
        door=(layout.exit_column, layout.exit_row),
        goal=(layout.exit_column, 0),
        cue=cue,
    )


def replay_actions(context: str, cue: str, actions: list[int]) -> list[dict[str, Any]]:
    """Replay one complete episode. Coordinates start at the upper left, facing north."""
    if type(context) is not str or context not in _ROOMS:
        raise ValueError("unsupported #705 context")
    if (
        type(cue) is not str
        or cue not in ("blue", "red")
        or ("-" in context and not context.endswith("-" + cue))
    ):
        raise ValueError("expected blue or red cue matching the probe context")
    layout = _ROOMS[context]
    limit = layout.action_limit
    if type(actions) is not list or not 1 <= len(actions) <= limit:
        raise ValueError(f"expected a list of 1..{limit} actions")

    room = _initial_room(layout, cue)
    trace = []
    for step, action in enumerate(actions, 1):
        if type(action) is not int or action not in range(len(_ACTIONS)):
            raise ValueError(f"step {step} requires an integer action in 0..6")
        name = _ACTIONS[action]
        reward = room.apply(name, step, limit)
        terminated = reward != 0.0
        truncated = step == limit
        if (terminated or truncated) != (step == len(actions)):
            raise ValueError(f"episode must end exactly at termination or timeout (step {step})")
        trace.append(
            {
                "step": step,
                "action": action,
                "action_name": name,
                "position": list(room.position),
                "direction": _DIRECTIONS[room.direction],
                "carrying": room.carrying,
                "door": room.door_state,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
            }
        )
    return trace

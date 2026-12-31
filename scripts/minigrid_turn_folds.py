"""Post-close route labels and mirror-disjoint TRAIN partitions for the bend study."""

from scripts import run_minigrid_recurrent_transfer as base
from scripts.run_minigrid_cue_reward import CUES, visible_cue
from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    predefined_bend_train_layouts,
    predefined_switchback_train_layouts,
)


def pattern(room: MiniGridKeyDoorLayout) -> str:
    """List the three egocentric turns after key realignment, including facing the door."""
    if room.geometry.startswith("bend_"):
        first = "L" if room.exit_column < room.center_column else "R"
        opposite = "R" if first == "L" else "L"
        # The far exit reverses the first turn. The near exit repeats it.
        return first + (opposite + first if room.exit_row == 2 else first + opposite)
    if room.geometry.startswith("switch_"):
        first = "L" if room.switch_side < 0 else "R"
        opposite = "R" if first == "L" else "L"
        lane = room.center_column + room.switch_side * room.lateral_steps
        outer = (room.exit_column - lane) * room.switch_side > 0
        return first + opposite + (first if outer else opposite)
    raise ValueError("expected a bend or switchback room")


def fold(room: MiniGridKeyDoorLayout) -> str:
    """Assign both mirror images and every occurrence of a turn string to one group."""
    return "alternating" if pattern(room) in ("LRL", "RLR") else "repeated"


def _validate(trace: base.Trace, room: MiniGridKeyDoorLayout, cue: str) -> None:
    """Check the full TRAIN path before any replay or policy fit."""
    if type(trace) is not tuple or len(trace) != 15:
        raise ValueError("expected a 15-action TRAIN trace")
    if any(type(step) is not tuple or len(step) != 3 for step in trace):
        raise ValueError("expected observation, action and reward")
    # Opposite cues after a key swap have the same actions. Check the actual cue as well.
    if visible_cue(trace[0][0])[1] != (2 if cue == "blue" else 0):
        raise ValueError("misaligned TRAIN cue")
    key = int((cue == "red") ^ room.swap_keys)
    first, second, last = (int(turn == "R") for turn in pattern(room))
    turns = (first, 2, second, 2, 2, last) if room.switch_side else (first, 2, 2, second, 2, last)
    expected = (2, key, 3, 1 - key, 2, 2, *turns, 5, 2, 2)
    for i, (_, action, reward) in enumerate(trace):
        if type(action) is not int or action != expected[i]:
            raise ValueError("misaligned TRAIN actions")
        if type(reward) is not float or not (0 < reward <= 1 if i == 14 else reward == 0):
            raise ValueError("expected a successful TRAIN trace with terminal reward only")


def split_demos(demos: tuple[base.Trace, ...]) -> dict[str, tuple[base.Trace, ...]]:
    """Partition the original #644 demonstrations in their fixed room and cue order."""
    rooms = predefined_bend_train_layouts() + predefined_switchback_train_layouts()
    schedule = tuple((r, c) for r in rooms for c in CUES)
    if type(demos) is not tuple or len(demos) != 32 or len(schedule) != 32:
        raise ValueError("expected 32 ordered TRAIN episodes")
    groups: dict[str, list[base.Trace]] = {"alternating": [], "repeated": []}
    for trace, (room, cue) in zip(demos, schedule, strict=True):
        _validate(trace, room, cue)
        groups[fold(room)].append(trace)
    if any(len(group) != 16 for group in groups.values()):
        raise ValueError("unbalanced turn split")
    return {name: tuple(group) for name, group in groups.items()}

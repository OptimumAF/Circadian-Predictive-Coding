"""Audit the four A-only warm traces before #615 color balancing. No simulator or fit."""

from hashlib import sha256
from typing import Any

import numpy as np

from scripts.run_minigrid_recurrent_transfer import Row, Trace
from src.adapters.minigrid_return_gru import COLOR_EXCHANGE, Observation, public_features
from src.core.minigrid_key_door import _public_image

_OPPOSITE = {"blue": "red", "red": "blue"}


def _check_receipt(row: Row, index: int, cue: str, controller: str, actions: list[int]) -> None:
    steps = len(actions)
    reward = 1 - 0.9 * (steps / 16) if controller == "teacher" else -1.0
    expected = dict(
        episode_id=f"gru-transfer-{index}",
        stage=0,
        role="train",
        group="train",
        context="A",
        cue=cue,
        controller=controller,
        actions=actions,
        rewards=[0.0] * (steps - 1) + [reward],
        status="complete",
        closed=True,
        terminated=True,
        truncated=False,
        total_return=reward,
        environment_steps=steps,
        environment_steps_attempted=steps,
        failure_work_may_be_unobserved=False,
    )
    if (
        type(row) is not dict
        or row != expected
        or any(type(row[k]) is not type(value) for k, value in expected.items())
    ):
        raise ValueError(f"invalid A TRAIN receipt for demonstration {index}")
    if any(type(a) is not int for a in row["actions"]) or any(
        type(r) is not float for r in row["rewards"]
    ):
        raise ValueError("expected native TRAIN actions and rewards")


def _check_view(frame: Observation, step: int, cue: str, key: str) -> None:
    """Check all cue/key/door pixels, including those beyond the GRU's local slots."""
    blue, red = 2, 0
    carried = blue if key == "blue" else red
    side = step in (3, 4)
    direction = (2 if key == "blue" else 0) if side else 3
    image = _public_image(frame)
    objects = {
        (int(x), int(y)): tuple(image[x, y])
        for x, y in zip(*np.where(np.isin(image[:, :, 0], (4, 5, 6))), strict=True)
    }
    expected: dict[tuple[int, int], tuple[int, int, int]] = {}
    if step == 0:
        expected[2, 6] = (6, blue if cue == "blue" else red, 0)
    if step <= 2:
        expected[2, 4 + step] = (5, blue, 0)
        expected[4, 4 + step] = (5, red, 0)
    if step == 3:
        expected[3, 5] = (5, carried, 0)
    if step >= 4:
        expected[3, 6] = (5, carried, 0)
    if step == 5:
        other = 4 if key == "blue" else 2
        expected[other, 6] = (5, 2 - carried, 0)
    # The neutral lock is lateral during pickup, then under the agent after crossing.
    if side:
        expected[5 if key == "blue" else 1, 6] = (4, 5, 2)
    elif step < 8:
        depth = 2 + min(step, 2) + int(step >= 6)
        expected[3, depth] = (4, 5, 0 if step == 7 else 2)
    if objects != expected or frame[-1] != 2 * direction / 3 - 1:
        raise ValueError(f"inconsistent A cue, key, door or heading at step {step}")

    # Relabel physical objects independently of the model's feature indexing.
    swapped = list(frame)
    for (x, y), (obj, color, _) in objects.items():
        if obj in (5, 6):
            swapped[3 * (7 * x + y) + 1] = 2 * (2 - int(color)) / 5 - 1
    original = public_features(frame)
    if public_features(tuple(swapped)) != tuple(original[i] for i in COLOR_EXCHANGE):
        raise ValueError("color exchange changed the A feature semantics")


def validate_sources(rows: list[dict[str, Any]], demos: tuple[Trace, ...]) -> dict[str, Any]:
    """Require the exact A TRAIN paths and return a compact, image-free audit."""
    if type(rows) is not list or type(demos) is not tuple or len(rows) != 4 or len(demos) != 4:
        raise ValueError("expected four ordered A TRAIN demonstrations")
    episodes = []
    for index, (row, trace) in enumerate(zip(rows, demos, strict=True)):
        cue = "blue" if index < 2 else "red"
        controller = "teacher" if index % 2 == 0 else "flipped_teacher"
        key = cue if controller == "teacher" else _OPPOSITE[cue]
        turn = 0 if key == "blue" else 1
        # Approach, turn, pick up, face north, approach and toggle. Wrong keys end here.
        actions = [2, 2, turn, 3, 1 - turn, 2, 5]
        if cue == key:
            actions.extend([2, 2])
        _check_receipt(row, index, cue, controller, actions)
        if type(trace) is not tuple or len(trace) != len(actions):
            raise ValueError("inconsistent A TRAIN trace length")
        for step, item in enumerate(trace):
            if type(item) is not tuple or len(item) != 3:
                raise ValueError("invalid A TRAIN transition")
            frame, action, reward = item
            if (
                type(action) is not int
                or action != actions[step]
                or type(reward) is not float
                or reward != row["rewards"][step]
            ):
                raise ValueError("inconsistent A TRAIN action or reward")
            _check_view(frame, step, cue, key)
        episodes.append(
            dict(
                episode_id=row["episode_id"],
                cue=cue,
                key=key,
                exchanged_cue=_OPPOSITE[cue],
                exchanged_key=_OPPOSITE[key],
                match=cue == key,
                steps=len(trace),
                total_return=row["total_return"],
                frames_sha256=sha256(repr(tuple(t[0] for t in trace)).encode("ascii")).hexdigest(),
            )
        )
    return dict(permutation=list(COLOR_EXCHANGE), episodes=episodes)

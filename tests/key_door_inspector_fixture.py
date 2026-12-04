"""Literal saved actions and observations for a synthetic key-and-door episode."""

from typing import Any


def literal_key_door_success() -> dict[str, Any]:
    observations = (
        (0, -1, -1, -1, 0, 0, 1, 0),
        (0, -1, 0, -1, 0, 0, 0, 0),
        (0, -0.5, 0, 0.5, 0, 0, 0, 0),
        (-1, 0, -1, -1, 0.5, 0, 0, 0),
        (-1, 0, -1, -1, 0, 1, 0, 0),
        (0, -0.5, 0, 0, 0, 1, 0, 0),
        (0.75, -1, 0, -1, 0, 1, 0, 0),
        (1, -1, 0, -1, 0, 1, 0, 0),
        (-1, -1, 0, -1, 1, 1, 0, 0),
    )
    actions = (0, 0, 3, 4, 1, 0, 4, 0)
    legal = ([0], [0, 2], [0, 1, 2, 3], [1, 4], [1], [0, 1, 2, 3], [2, 4], [0, 2])
    transitions = [
        dict(
            observation=list(observations[step]),
            next_observation=list(observations[step + 1]),
            legal_actions=allowed,
            action=action,
            probabilities=[float(index == action) for index in range(5)],
            applied=True,
            reward=float(step == len(actions) - 1),
            terminal=step == len(actions) - 1,
        )
        for step, (action, allowed) in enumerate(zip(actions, legal, strict=True))
    ]
    return {
        "identity": dict(
            method="recurrent_bc",
            seed=17,
            actor_version="example",
            task_sequence=["A"],
            checkpoint_updates=192,
            replay_enabled=False,
        ),
        "checkpoint_updates": 192,
        "context": "A",
        "cue": 1,
        "layout_partition": "known_layout",
        "layout": dict(layout_id="A", rotation=0, branch_row=2, swap_keys=False, appearance=0.0),
        "phase": "evaluation",
        "execution_origin": "live_environment",
        "checkpoint_origin": "owned_native_checkpoint",
        "learning_active": False,
        "status": "complete",
        "reason": None,
        "state_unchanged": True,
        "outcome": "success",
        "success": True,
        "terminal": True,
        "return": 1.0,
        "num_classes": 5,
        "observation_dim": 8,
        "max_steps": 12,
        "steps_executed": len(actions),
        "prediction_calls_attempted": len(actions),
        "prediction_calls_returned": len(actions),
        "transitions": transitions,
    }

"""Invented scores with the fixed public protocol fields for the pure candidate check."""

from typing import Any

import pytest

from tools.check_installed_reward_candidate import verify


def _plan() -> dict[str, Any]:
    return {
        "study": "R4.2-705",
        "warm": "A only, blue then red each true and flipped teacher, #605 96 Adam updates",
        "models": [76, 77, 78, 79],
        "arms": ["frozen", "reinforce"],
        "parameters": 4647,
        "stages": ["A", "B", "C_train", "A"],
        "train": "16 episodes per stage, alternate blue/red, seed 17, full softmax",
        "draws": "PCG64([705, model seed, stage 1..4, episode 0..15]), paired across arms",
        "update": "one SGD step per episode, gamma^t G_t, gamma .95, lr 0 vs .05, no baseline",
        "probe_test": "greedy seed 23, A/B/C_train before and after stages, final E/F only",
        "limits": {
            "resets": 788,
            "steps": 12608,
            "steps_per_episode": 16,
            "warm_updates": 384,
            "reward_steps": 512,
            "seconds": 600,
            "rss_bytes": 1073741824,
            "report_bytes": 8388608,
        },
    }


def _arm(
    sampled: tuple[int, ...], greedy: tuple[int, ...], penalties: int, total_return: float
) -> dict[str, Any]:
    stages = ("1 A", "2 B", "3 C_train", "4 A")
    probes = ("initial", "current", "old", "unseen", "E", "F")
    scores: dict[str, dict[str, Any]] = {
        probe: {"episodes": count, "successes": hits}
        for probe, count, hits in zip(probes, (24, 32, 40, 24, 8, 8), greedy, strict=True)
    }
    scores["F"].update(penalties=penalties, total_return=total_return)
    return {
        "sampled": {
            stage: {"episodes": 64, "successes": hits}
            for stage, hits in zip(stages, sampled, strict=True)
        },
        "greedy": scores,
    }


def _replay(*, concentrated: bool = False) -> dict[str, Any]:
    if concentrated:
        frozen = _arm((61, 60, 0, 0), (24, 24, 0, 0, 0, 2), 0, 0.875)
        reinforce = _arm((0, 0, 53, 64), (0, 0, 40, 0, 8, 2), 1, -0.125)
    else:
        frozen = _arm((61, 20, 20, 20), (12, 12, 12, 8, 4, 2), 0, 0.875)
        reinforce = _arm((30, 30, 30, 27), (10, 10, 12, 12, 4, 2), 1, -0.125)
    return {
        "mode": "recorded_actions",
        "study": "R4.2-705",
        "source_sha256": "7539f23fa0f778e5ba9096ff49ee83acaef917072457a154b485396244fb95a4",
        "episodes": 788,
        "actions": 10100,
        "arms": {"frozen": frozen, "reinforce": reinforce},
        "trace": {
            "number": 788,
            "seed": 79,
            "arm": "reinforce",
            "context": "F-red",
            "cue": "red",
            "stage": 4,
            "role": "probe_test",
        },
    }


@pytest.mark.parametrize("concentrated", [False, True])
def test_candidate_accepts_different_distributions_with_the_same_required_totals(concentrated):
    assert verify(_replay(concentrated=concentrated), _plan()) == {
        "study": "R4.2-705",
        "episodes": 788,
        "actions": 10100,
        "plan_only": True,
    }


@pytest.mark.parametrize(
    ("path", "replacement"),
    [
        ("mode", "invented"),
        ("study", "invented"),
        ("source_sha256", "a" * 64),
        ("episodes", 788.0),
        ("actions", 10099),
        ("trace.number", 787),
        ("trace.seed", 78),
        ("trace.arm", "frozen"),
        ("trace.context", "F-blue"),
        ("trace.cue", "blue"),
        ("trace.stage", 4.0),
        ("trace.role", "train"),
        ("arms.frozen.sampled.3 C_train.episodes", 63),
        ("arms.reinforce.sampled.4 A.successes", 26),
        ("arms.frozen.greedy.initial.episodes", 24.0),
        ("arms.reinforce.greedy.old.successes", 13),
        ("arms.frozen.greedy.F.penalties", False),
        ("arms.reinforce.greedy.F.penalties", 0),
        ("arms.frozen.greedy.F.total_return", -0.125),
        ("arms.reinforce.greedy.F.total_return", 0.875),
    ],
)
def test_rejects_drift_in_the_recorded_summary(path, replacement):
    replay = _replay()
    *prefix, key = path.split(".")
    target = replay
    for part in prefix:
        target = target[part]
    assert key in target
    target[key] = replacement
    with pytest.raises(ValueError):
        verify(replay, _plan())


def test_rejects_wrong_members_even_when_counts_match():
    replay = _replay()
    arms = replay["arms"]
    arms["invented"] = arms["frozen"]
    with pytest.raises(ValueError):
        verify(replay, _plan())

    replay = _replay()
    del replay["arms"]["reinforce"]
    with pytest.raises(ValueError):
        verify(replay, _plan())

    replay = _replay()
    sampled = replay["arms"]["frozen"]["sampled"]
    sampled["3 C"] = sampled.pop("3 C_train")
    with pytest.raises(ValueError):
        verify(replay, _plan())


def test_rejects_invalid_scores_even_when_totals_match():
    replay = _replay()
    sampled = replay["arms"]["frozen"]["sampled"]
    sampled["1 A"]["successes"] = 60
    sampled["2 B"]["successes"] = 21
    with pytest.raises(ValueError):
        verify(replay, _plan())

    replay = _replay(concentrated=True)
    greedy = replay["arms"]["reinforce"]["greedy"]
    greedy["old"]["successes"] = 41
    greedy["unseen"]["successes"] = -1
    with pytest.raises(ValueError):
        verify(replay, _plan())


@pytest.mark.parametrize(
    ("key", "replacement"),
    [
        ("models", [79, 78, 77, 76]),
        ("arms", ["reinforce", "frozen"]),
        ("stages", ["A", "B", "C_train", "B"]),
        ("parameters", 4647.0),
        ("update", "invented"),
        ("extra", True),
    ],
)
def test_rejects_a_changed_plan(key, replacement):
    plan = _plan()
    plan[key] = replacement
    with pytest.raises(ValueError):
        verify(_replay(), plan)


def test_rejects_a_changed_limit():
    plan = _plan()
    plan["limits"]["rss_bytes"] += 1
    with pytest.raises(ValueError):
        verify(_replay(), plan)

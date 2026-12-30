"""Synthetic matched curricula exercise the ordinary one-action GRU path."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import run_minigrid_spacing as study
from src.adapters.minigrid_return_gru import public_features


def frame(*objects: tuple[int, int, int]) -> tuple[float, ...]:
    data = [-1.0] * 148
    for x, obj, color in objects:
        offset = (x * 7 + 6) * 3
        data[offset : offset + 2] = [obj / 5 - 1, color * 2 / 5 - 1]
    return tuple(data)


class Room:
    legal_actions = tuple(range(7))
    terminal = closed = False
    steps = 0
    reward = 0.0
    mismatch = False

    def __init__(
        self, layout: Any, cue: str, seed: int, max_steps: int, *, role: str, episode_id: str
    ):
        assert max_steps == 16 and layout.context != "D"
        assert role == (layout.spacing_role or role)
        assert seed == (17 if role == "train" else 23)
        self.distance = layout.start_row - layout.branch_row
        self.length = layout.start_row + 1
        self.diff = self.mismatch and layout.context == "long_train"
        self.color = 2 if cue == "blue" else 0
        self.target = int((cue == "red") ^ layout.swap_keys)
        self.branch = frame(
            (2, 5, 0 if layout.swap_keys else 2), (4, 5, 2 if layout.swap_keys else 0)
        )
        self.observation = frame((2, 6, self.color))
        self.chosen = -1

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def step(self, action):
        if self.steps == self.distance:
            self.chosen = action
        self.steps += 1
        self.observation = self.branch if self.steps == self.distance else frame()
        if self.steps == self.length:
            self.terminal = True
            self.reward = (0.4 if self.diff else 0.5) if self.chosen == self.target else -1.0
        return {"reward": self.reward}

    @property
    def report(self):
        return dict(
            closed=self.closed,
            terminated=self.terminal,
            truncated=False,
            environment_steps=self.steps,
            environment_steps_attempted=self.steps,
            failure_work_may_be_unobserved=False,
            total_return=self.reward,
        )


class Teacher:
    def choose_action(self, obs):
        features = public_features(obs)
        if any(features[:2]):
            self.blue = features[0]
        return int(features[2] != self.blue) if any(features[2:4]) else 2


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    created: list[Any] = []

    class Policy:
        updates = updates_attempted = calls = 0

        def __init__(self, *, seed):
            self.seed = seed
            created.append(self)

        def digest(self):
            return str((self.seed, self.updates))

        def fit(self, episodes, guard):
            guard()
            assert all(not other.calls for other in created)
            assert len(episodes) == 4 * (self.updates // 96 + 1)
            assert [e[-1][2] for e in episodes] == [0.5, -1.0] * (
                len(episodes) // 2
            ) or Room.mismatch
            self.updates += 96
            self.updates_attempted += 96
            return dict(transitions=sum(map(len, episodes)), updates=96)

        def act(self, obs, hidden):
            assert len(created) == 6 and all(other.updates == 384 for other in created)
            self.calls += 1
            bits = public_features(obs)
            if any(bits[:2]):
                assert hidden is None
                return 2, (bits[0], 0)
            blue, age = hidden
            # Deliberately turn early on the second blank. A repeat rule would mask this.
            action = int(bits[2] != blue) if any(bits[2:4]) else (0 if age == 1 else 2)
            return action, (blue, age + 1)

    sampler = study.ProcessRssSampler
    monkeypatch.setattr(
        study, "ProcessRssSampler", lambda **kw: sampler(read_rss_bytes=lambda: 4096, **kw)
    )
    monkeypatch.setattr(study, "require_torch", lambda: SimpleNamespace(get_num_threads=lambda: 1))
    monkeypatch.setattr(study, "ReturnGRU", Policy)
    monkeypatch.setattr(study.base, "MiniGridKeyDoor", Room)
    monkeypatch.setattr(study.base, "CueKeyDoorTeacher", Teacher)
    return created


def test_all_models_are_frozen_before_unassisted_evaluation(models, tmp_path: Path):
    assert study.main(["--describe"]) == 0 and not models
    path = tmp_path / "report.json"
    assert study.main(["--output", str(path)]) == 0
    report = json.loads(path.read_bytes())
    assert report["status"] == "complete"
    assert [m.seed for m in models] == [61, 62, 63] * 2
    for i, name in enumerate(("control", "varied")):
        arm = report["arms"][name]
        assert arm["updates"] == arm["updates_attempted"] == 1152
        assert arm["work"]["closes_confirmed"] == 64
        assert arm["work"]["policy_calls"] == sum(m.calls for m in models[i * 3 : i * 3 + 3])
        assert [s["context"] for s in arm["stages"]] == [
            "A",
            "B",
            "C_train",
            ("short_train", "long_train")[i],
        ]
        rows = arm["episodes"]
        assert len(rows) == 64
        assert all(r["role"] == "train" for r in rows[:16])
        for j, seed in enumerate((61, 62, 63)):
            start = 16 + j * 16
            probes = rows[start : start + 16]
            assert all(r["role"] == "probe_test" and r["model_seed"] == seed for r in probes)
            assert [r["cue"] for r in probes] == ["blue", "red"] * 8
            assert [r["context"] for r in probes] == [
                "A",
                "A",
                "B",
                "B",
                "C_train",
                "C_train",
                "E-blue",
                "E-red",
                "F-blue",
                "F-red",
                "middle_probe",
                "middle_probe",
                "far_probe",
                "far_probe",
                "far_swapped_probe",
                "far_swapped_probe",
            ]
            scores = arm["scores"][str(seed)]
            assert scores["three"]["early_turns"] == scores["five"]["early_turns"] == 4
            assert scores["familiar"]["on_time"] == 6
            assert all(r["actions"][:3] == [2, 2, 0] for r in probes[8:])
    with pytest.raises(FileExistsError):
        study.main(["--output", str(path)])
    assert len(models) == 6


def test_mismatched_training_rewards_prevent_all_probes(models, monkeypatch):
    monkeypatch.setattr(Room, "mismatch", True)
    report = study.run()
    assert report["status"] == "incomplete" and "unmatched" in report["reason"]
    assert all(not m.calls for m in models)
    assert all("scores" not in arm for arm in report["arms"].values())


def test_changed_digest_withholds_even_completed_scores(models, monkeypatch):
    policy = study.ReturnGRU
    monkeypatch.setattr(policy, "digest", lambda self: str((self.seed, self.updates, self.calls)))
    report = study.run()
    assert "changed frozen policy" in report["reason"]
    assert report["status"] == "incomplete"
    assert all("scores" not in arm for arm in report["arms"].values())
    assert models[0].calls and not any(m.calls for m in models[1:])

"""Synthetic approach paths isolate timing from cue inversion and native reward."""

import json
from pathlib import Path
from typing import Any

import pytest

from scripts import run_minigrid_cue_timing as study
from src.adapters.minigrid_return_gru import public_features


def frame(*objects: tuple[int, int, int]) -> tuple[float, ...]:
    pixels = [-1.0] * 148
    for x, kind, color in objects:
        start = (7 * x + 6) * 3
        pixels[start : start + 2] = [kind / 5 - 1, color * 2 / 5 - 1]
    return tuple(pixels)


class Episode:
    drift = False
    legal_actions = tuple(range(7))
    terminal = closed = False
    steps = 0
    reward = 0.0

    def __init__(
        self, layout: Any, cue: str, seed: int, max_steps: int, *, role: str, episode_id: str
    ) -> None:
        assert max_steps == 16 and layout.context != "D"
        assert seed == (17 if role == "train" else 23)
        if role == "train":
            assert layout.context in ("A", "B", "C_train")
        self.index = int(episode_id.split("-")[-1])
        self.distance = 3 if layout.context.startswith("F-") else 2
        left, right = (0, 2) if layout.swap_keys else (2, 0)
        color = 2 if cue == "blue" else 0
        self.target = 0 if color == left else 1
        self.branch = frame((2, 5, left), (4, 5, right))
        self.observation = frame((2, 6, color))

    def __enter__(self) -> "Episode":
        return self

    def __exit__(self, *args: Any) -> None:
        self.closed = True

    def step(self, action: int) -> dict[str, float]:
        if self.steps == self.distance or action != 2:
            self.terminal = True
            self.reward = 0.5 if self.steps == self.distance and action == self.target else -1.0
        self.steps += 1
        self.observation = self.branch if self.steps == self.distance else frame()
        if self.drift and self.index == 37 and self.steps == 1:
            self.observation = self.observation[:-1] + (1.0,)
        return {"reward": self.reward}

    @property
    def report(self) -> study.Row:
        return dict(
            closed=self.closed,
            terminated=self.terminal,
            truncated=False,
            total_return=self.reward,
            environment_steps=self.steps,
            environment_steps_attempted=self.steps,
            failure_work_may_be_unobserved=False,
        )


class Teacher:
    blue = False

    def choose_action(self, observation: study.Frame) -> int:
        bits = public_features(observation)
        if any(bits[:2]):
            self.blue = bool(bits[0])
        return int(bool(bits[2]) != self.blue) if any(bits[2:4]) else 2


class Model:
    parameter_count = 1
    updates = updates_attempted = calls = 0
    mutate = False

    def digest(self) -> str:
        return str((self.updates, self.calls if self.mutate else 0))

    def fit(self, episodes: tuple[study.base.Trace, ...], guard: Any) -> study.Row:
        assert not self.calls
        assert len(episodes) == 4 * (1 + self.updates // 96)
        assert all(e[0][0] == episodes[i ^ 1][0][0] for i, e in enumerate(episodes))
        assert [e[-1][2] for e in episodes] == [0.5, -1.0] * (len(episodes) // 2)
        guard()
        self.updates += 96
        self.updates_attempted += 96
        return {"transitions": sum(map(len, episodes)), "updates": 96}

    def act(self, observation: study.Frame, hidden: Any) -> tuple[int, Any]:
        self.calls += 1
        bits = public_features(observation)
        if any(bits[:2]):
            assert hidden is None
            return 2, (bool(bits[0]), 0)
        blue, age = hidden
        if any(bits[2:4]):
            return int(bool(bits[2]) != blue), hidden
        # Unmodified policy turns early on a second blank, even with the cue intact.
        return (0 if age else 2), (blue, age + 1)


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> Model:
    model = Model()
    monkeypatch.setattr(study.base, "MiniGridKeyDoor", Episode)
    monkeypatch.setattr(study.base, "CueKeyDoorTeacher", Teacher)
    monkeypatch.setattr(study.base, "_new_model", lambda: model)
    sampler = study.ProcessRssSampler
    monkeypatch.setattr(
        study, "ProcessRssSampler", lambda **kw: sampler(read_rss_bytes=lambda: 1024, **kw)
    )
    return model


def test_controlled_choice_is_separate_from_unassisted_transfer(scripted: Model) -> None:
    report = study.run()
    assert report["status"] == "complete", report.get("reason")
    assert report["gru_calls"] == scripted.calls == report["work"]["policy_calls"] - 6
    assert report["work"]["closes_confirmed"] == 68
    assert report["updates"] == 384
    ordinary, repeat = (report["scores"][name] for name in study.CLOCKS)
    assert ordinary["F"]["early_turns"] == 2 and ordinary["F"]["reached_branch"] == 0
    assert repeat["F"]["successes"] == 2 and repeat["F"]["total_return"] == 1.0
    assert ordinary["guided_true"]["overrides"] == 2
    assert repeat["guided_true"]["overrides"] == 0
    for arm in (ordinary, repeat):
        assert arm["guided_true"]["matches"] == arm["guided_flipped"]["matches"] == 8
        assert arm["guided_flipped"]["successes"] == 0
        assert arm["guided_true"]["successes"] == 8
        assert arm["familiar"]["successes"] == 6 and arm["E"]["successes"] == 2
    rows = report["episodes"]
    assert all(e["role"] == "train" for e in rows[:16])
    assert all(e["role"] == "probe_test" for e in rows[16:])
    assert all(not e["flipped"] and not e["guided_steps"] for e in rows[16:36])
    for i in range(36, 68, 4):
        quartet = rows[i : i + 4]
        assert len({e["approach_sha256"] for e in quartet}) == 1
        assert [e["flipped"] for e in quartet] == [False, True] * 2
        assert quartet[0]["branch_action"] != quartet[1]["branch_action"]


@pytest.mark.parametrize("fault", ["path", "weights"])
def test_invalid_comparison_is_unscored(
    scripted: Model, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    if fault == "path":
        monkeypatch.setattr(Episode, "drift", True)
    else:
        scripted.mutate = True
    report = study.run()
    assert report["status"] == "incomplete" and "scores" not in report
    assert ("paths differed" if fault == "path" else "changed weights") in report["reason"]
    assert report["work"]["closes_confirmed"] == len(report["episodes"])


def test_cli_is_exclusive_and_description_does_not_execute(
    scripted: Model, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert study.main(["--describe"]) == 0 and scripted.updates == 0
    assert json.loads(capsys.readouterr().out)["limits"]["steps"] == 1088
    output = tmp_path / "case.json"
    assert study.main(["--output", str(output)]) == 0
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        study.main(["--output", str(output)])
    assert before == output.read_bytes() and len(before) <= 256 * 1024

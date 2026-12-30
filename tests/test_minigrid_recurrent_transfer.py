"""Scripted rooms distinguish TRAIN frames, evaluation state, and incomplete work."""

import json
from pathlib import Path
from typing import Any

import pytest

from scripts import run_minigrid_recurrent_transfer as study

EMPTY = (-1.0,) * 148


class Policy:
    parameter_count = 3
    updates_attempted = 0
    updates = 0
    mutate = False
    illegal = False

    def __init__(self) -> None:
        self.fits: list[tuple[study.Trace, ...]] = []
        self.states: list[Any] = []

    def fit(self, episodes: tuple[study.Trace, ...], guard: Any) -> dict[str, int]:
        guard()
        self.fits.append(episodes)
        self.updates += 96
        self.updates_attempted += 96
        return {"transitions": sum(map(len, episodes)), "updates": 96}

    def digest(self) -> str:
        return str((self.updates, len(self.states) if self.mutate else 0))

    def act(self, observation: tuple[float, ...], hidden: Any) -> tuple[int, int]:
        self.states.append(hidden)
        return (7 if self.illegal else 0 if hidden is None else hidden), 2


class Episode:
    broken = ""
    legal_actions = tuple(range(7))
    terminal = False
    closed = False

    def __init__(
        self, layout: Any, cue: str, seed: int, max_steps: int, *, role: str, episode_id: str
    ) -> None:
        assert max_steps == 16 and layout.context != "D"
        assert seed == (17 if role == "train" else 23)
        if layout.context.startswith(("E-", "F-")):
            assert role == "probe_test" and layout.context.endswith("-" + cue)
        self.color = 2 if cue == "blue" else 0
        self.observation = (
            (0.2, self.color * 0.4 - 1, -1.0) + EMPTY[3:-1] + (1.0 if role == "train" else -1.0,)
        )
        self.actions: list[int] = []
        self.reward = 0.0

    def __enter__(self) -> "Episode":
        return self

    def __exit__(self, *args: Any) -> None:
        self.closed = True

    def step(self, action: int) -> dict[str, float]:
        self.actions.append(action)
        if self.broken == "step":
            raise RuntimeError("interrupted step")
        self.observation = EMPTY
        self.terminal = len(self.actions) == 2
        if self.terminal:
            self.reward = 0.5 if action == self.color else -1.0
        return {"reward": self.reward}

    @property
    def report(self) -> study.Row:
        return dict(
            closed=self.closed,
            terminated=self.terminal,
            truncated=False,
            total_return=self.reward,
            environment_steps=len(self.actions) if not self.broken else 0,
            environment_steps_attempted=len(self.actions),
            failure_work_may_be_unobserved=self.broken == "step",
        )


class Teacher:
    color: int

    def choose_action(self, observation: tuple[float, ...]) -> int:
        if observation == EMPTY:
            return self.color
        self.color = 0 if observation[1] == -1.0 else 2
        return 1


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> Policy:
    policy = Policy()
    monkeypatch.setattr(study, "_new_model", lambda: policy)
    monkeypatch.setattr(study, "MiniGridKeyDoor", Episode)
    monkeypatch.setattr(study, "CueKeyDoorTeacher", Teacher)
    sampler = study.ProcessRssSampler
    monkeypatch.setattr(
        study, "ProcessRssSampler", lambda **kw: sampler(read_rss_bytes=lambda: 4096, **kw)
    )
    return policy


def test_frozen_transfer_schedule_and_isolation(scripted: Policy) -> None:
    report = study.run()
    assert report["status"] == "complete", report.get("reason")
    assert report["work"] == dict(
        resets_attempted=72,
        resets_returned=72,
        closes_confirmed=72,
        steps_attempted=144,
        steps_returned=144,
        teacher_calls=32,
        policy_calls=112,
    )
    assert report["updates_attempted"] == report["updates"] == 384
    assert [stage["room"] for stage in report["stages"]] == ["A", "B", "C_train", "A"]
    assert [len(fit) for fit in scripted.fits] == [4, 8, 12, 16]
    for fit in scripted.fits:
        assert fit == scripted.fits[-1][: len(fit)]
        assert all(trace[0][0][-1] == 1.0 for trace in fit)
        assert fit[0][0][0] == fit[1][0][0] != fit[2][0][0] == fit[3][0][0]
        assert [trace[-1][1:] for trace in fit] == [(2, 0.5), (0, -1.0), (0, 0.5), (2, -1.0)] * (
            len(fit) // 4
        )
    for stage, size in enumerate((6, 6, 6, 10), start=1):
        rows = [r for r in report["episodes"] if r["stage"] == stage and r["role"] == "probe_test"]
        assert [r["controller"] for r in rows] == ["recurrent"] * size + ["reset_each_step"] * size
        assert [r["actions"] for r in rows] == [[0, 2]] * size + [[0, 0]] * size
        assert [r["context"] for r in rows[:size]] == ["A", "A", "B", "B", "C_train", "C_train"] + (
            ["E-blue", "E-red", "F-blue", "F-red"] if stage == 4 else []
        )
    for arm in study.ARMS:
        for group, count in zip(
            ("current", "old", "unseen", "E", "F"), (8, 10, 6, 2, 2), strict=True
        ):
            assert report["scores"][arm][group] == {
                "episodes": count,
                "successes": count // 2,
                "return": -count / 4,
            }


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("illegal", "illegal action"),
        ("mutate", "changed policy weights"),
        ("step", "interrupted step"),
        ("receipt", "inconsistent native receipt"),
    ],
)
def test_failure_keeps_attempts_and_withholds_scores(
    scripted: Policy, monkeypatch: pytest.MonkeyPatch, fault: str, reason: str
) -> None:
    if fault in ("illegal", "mutate"):
        setattr(scripted, fault, True)
    else:
        monkeypatch.setattr(Episode, "broken", fault)
    report = study.run()
    assert report["status"] == "incomplete" and reason in report["reason"]
    assert "scores" not in report
    work = report["work"]
    assert 0 < work["closes_confirmed"] == work["resets_attempted"] < 72
    if fault == "step":
        assert work["steps_attempted"] == 1 and work["steps_returned"] == 0
        assert report["episodes"][0]["failure_work_may_be_unobserved"]


def test_output_is_exclusive_and_budget_failure_retained(
    scripted: Policy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert study.main(["--describe"]) == 0
    assert json.loads(capsys.readouterr().out)["limits"]["steps"] == 1152
    monkeypatch.setattr(study, "MAX_RSS", 4095)
    path = tmp_path / "failed.json"
    assert study.main(["--output", str(path)]) == 1
    before = path.read_bytes()
    assert json.loads(before)["work"]["resets_attempted"] == 0
    assert "resource limit" in json.loads(before)["reason"]
    with pytest.raises(FileExistsError):
        study.main(["--output", str(path)])
    assert path.read_bytes() == before and not scripted.fits

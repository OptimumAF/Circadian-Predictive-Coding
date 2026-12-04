"""Literal checks for public cue memory, matched returns, and native lifecycle wiring."""

import json
from pathlib import Path
from typing import Any

import pytest

from scripts import run_minigrid_cue_reward as study

TERMINAL_OBS = (-1.0,) * 148


def with_ball(color: int) -> study.Observation:
    return (0.2, 2.0 * color / 5.0 - 1.0, -1.0) + TERMINAL_OBS[3:]


def test_reward_only_uses_return_mean_and_role_boundary() -> None:
    blue = with_ball(2)
    red = with_ball(0)
    assert study.flipped_public_cue(blue) == red
    assert study.flipped_public_cue(red) == blue
    trace = [
        study.Trace(
            "train",
            (study.Transition(blue, 2, 0.0), study.Transition(TERMINAL_OBS, 1, 0.5)),
        ),
        study.Trace(
            "train",
            (study.Transition(red, 2, 0.0), study.Transition(TERMINAL_OBS, 0, 0.5)),
        ),
    ]
    work = study.Work()
    guarded: list[None] = []
    plain = study.fit(trace, remember=False, work=work, guard=lambda: guarded.append(None))
    cue = study.fit(trace, remember=True, work=work, guard=lambda: guarded.append(None))
    assert work.backups == len(guarded) == 8
    assert plain[blue][2] == (0.475, 1)
    assert study.greedy(plain, TERMINAL_OBS, None) == 0
    assert study.greedy(cue, TERMINAL_OBS, 2) == 1
    assert study.greedy(cue, TERMINAL_OBS, 0) == 0
    assert study.greedy(cue, TERMINAL_OBS, None) == 6
    with pytest.raises(ValueError, match="only nonempty TRAIN traces"):
        study.fit(
            [study.Trace("probe_test", trace[0].transitions)],
            remember=True,
            work=work,
            guard=lambda: guarded.append(None),
        )
    assert work.backups == 8


def test_public_command_collects_before_fitting_and_probes_after_both_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    setup: list[tuple[str, str, str, int]] = []
    closed: list[str] = []
    fit_counts: list[int] = []
    sampler = study.ProcessRssSampler
    monkeypatch.setattr(
        study,
        "ProcessRssSampler",
        lambda interval_seconds: sampler(
            interval_seconds=interval_seconds, read_rss_bytes=lambda: 32 * 1024**2
        ),
    )

    class Episode:
        def __init__(
            self, layout: Any, cue: str, seed: int, max_steps: int, *, role: str, episode_id: str
        ) -> None:
            assert max_steps == 16
            assert layout.context in ("A", "B", "C_train")
            assert role == "train" or len(fit_counts) == 2
            setup.append((layout.context, cue, role, seed))
            self.uid = episode_id
            self.color = 0 if cue == "red" else 2
            self.observation = with_ball(self.color)
            self.legal_actions = tuple(range(7))
            self.steps = 0
            self.terminal = False
            self.closed = False
            self.reward = 0.0

        def __enter__(self) -> "Episode":
            return self

        def __exit__(self, *args: object) -> None:
            self.closed = True
            closed.append(self.uid)

        def step(self, action: int) -> dict[str, Any]:
            self.steps += 1
            self.terminal = self.steps == 2
            self.observation = TERMINAL_OBS
            if self.terminal:
                self.reward = 0.7 if action == self.color else -1.0
            return {"reward": self.reward}

        @property
        def report(self) -> dict[str, Any]:
            return {
                "closed": self.closed,
                "terminated": self.terminal,
                "truncated": False,
                "total_return": self.reward,
                "environment_steps_attempted": self.steps,
                "environment_steps": self.steps,
                "failure_work_may_be_unobserved": False,
            }

    class Teacher:
        def __init__(self) -> None:
            assert len(setup) <= 12
            self.color: int | None = None

        def choose_action(self, observation: study.Observation) -> int:
            if self.color is None:
                self.color = study.visible_cue(observation)[1]
                return 5
            return self.color

    original_fit = study.fit

    def fit(traces: list[study.Trace], **options: Any) -> study.Table:
        assert len(setup) == len(closed) == 12
        fit_counts.append(len(traces))
        return original_fit(traces, **options)

    monkeypatch.setattr(study, "MiniGridKeyDoor", Episode)
    monkeypatch.setattr(study, "CueKeyDoorTeacher", Teacher)
    monkeypatch.setattr(study, "fit", fit)
    assert study.main(["--describe"]) == 0
    assert json.loads(capsys.readouterr().out)["final_calls"] == 0
    assert not setup
    target = tmp_path / "out.json"
    assert study.main(["--output", str(target)]) == 0
    outcome = json.loads(target.read_text(encoding="utf8"))
    assert len(setup) == len(set(closed)) == 24
    assert {row[2:] for row in setup[:12]} == {("train", 17)}
    assert {row[2:] for row in setup[12:]} == {("probe_test", 23)}
    assert outcome["work"]["teacher_calls"] == outcome["work"]["policy_calls"] == 24
    assert outcome["work"]["backups"] == 48
    assert outcome["methods"]["memoryless"]["successes"] == 3
    assert outcome["methods"]["remembered_cue"]["successes"] == 6
    with pytest.raises(FileExistsError):
        study.main(["--output", str(target)])

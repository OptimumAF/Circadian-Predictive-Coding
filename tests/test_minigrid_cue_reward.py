"""Literal checks for public cue memory, matched returns, and native lifecycle wiring."""

from copy import deepcopy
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


Script = tuple[list[tuple[str, str, str, int]], list[str]]


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> Script:
    setup: list[tuple[str, str, str, int]] = []
    closed: list[str] = []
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
            setup.append((layout.context, cue, role, seed))
            self.uid = episode_id
            self.color = 0 if cue == "red" else 2
            # Distinct public directions separate rooms. Both cues lead to the
            # same second view in each room, so the controller must remember.
            heading = {"A": -1.0, "B": -1.0 / 3, "C_train": 1.0 / 3}[layout.context]
            self.hidden = TERMINAL_OBS[:-1] + (heading,)
            self.observation = with_ball(self.color)[:-1] + (heading,)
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
            self.observation = self.hidden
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
            assert setup[-1][2] == "train"
            self.color: int | None = None

        def choose_action(self, observation: study.Observation) -> int:
            if self.color is None:
                self.color = study.visible_cue(observation)[1]
                return 5
            return self.color

    monkeypatch.setattr(study, "MiniGridKeyDoor", Episode)
    monkeypatch.setattr(study, "CueKeyDoorTeacher", Teacher)
    return setup, closed


def test_public_command_collects_before_fitting_and_probes_after_both_fits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scripted: Script,
) -> None:
    setup, closed = scripted
    fit_counts: list[int] = []
    original_fit = study.fit

    def fit(traces: list[study.Trace], **options: Any) -> study.Table:
        assert len(setup) == len(closed) == 12
        fit_counts.append(len(traces))
        return original_fit(traces, **options)

    def checked_greedy(*args: Any) -> int:
        assert len(fit_counts) == 2
        return original_greedy(*args)

    original_greedy = study.greedy
    monkeypatch.setattr(study, "greedy", checked_greedy)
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


def test_carried_table_adds_each_visit_and_compares_means_without_charging_probes() -> None:
    start = with_ball(2)

    def trace(action: int, reward: float) -> study.Trace:
        return study.Trace(
            "train",
            (study.Transition(start, 5, 0.0), study.Transition(TERMINAL_OBS, action, reward)),
        )

    work = study.Work()
    table: study.Table = {}
    for batch in ([trace(0, 1.0)], [trace(0, 0.0), trace(0, 0.0), trace(1, 0.5)]):
        assert study.fit(batch, remember=True, work=work, guard=lambda: None, table=table) is table
    assert table[study.state_key(start, 2)][5] == (0.95 * 1.5, 4)
    assert table[study.state_key(TERMINAL_OBS, 2)] == {0: (1.0, 3), 1: (0.5, 1)}
    assert study.greedy(table, TERMINAL_OBS, 2) == 1
    before = deepcopy(table)
    probe = study.Trace("probe_test", trace(0, 4.0).transitions)
    with pytest.raises(ValueError, match="TRAIN"):
        study.fit([trace(0, 2.0), probe], remember=True, work=work, guard=lambda: None, table=table)
    assert table == before and work.backups == 8


def test_recurring_command_retains_old_rooms_and_refits_only_new_rows(
    scripted: Script,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    setup, closed = scripted
    methods = ["current_only", "cumulative"]
    stages = ["A", "B", "C_train", "A"]
    rooms = stages[:3]
    cues = ["blue", "red"]
    assert study.main(["--describe", "--recurring"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert not setup and plan["stages"] == stages and plan["methods"] == methods
    assert plan["training_episodes"] == 16 and plan["development_episodes_per_method"] == 24
    assert plan["final_calls"] == 0
    assert [
        plan["limits"][key] for key in ("resets", "steps", "backups", "backups_per_method")
    ] == [64, 1024, 512, 256]
    assert study.describe()["limits"]["backups"] == 384
    original = study.fit
    fits: list[tuple[study.Table, study.Table]] = []

    def fit(traces: list[study.Trace], **options: Any) -> study.Table:
        assert len(setup) == len(closed) == 4 + 16 * (len(fits) // 2)
        assert len(traces) == 4 and options["remember"]
        assert all(trace.role == "train" for trace in traces)
        assert all(table == frozen for table, frozen in fits[-2:])
        table = original(traces, **options)
        fits.append((table, deepcopy(table)))
        return table

    monkeypatch.setattr(study, "fit", fit)
    target = tmp_path / "sequence.json"
    assert study.main(["--recurring", "--output", str(target)]) == 0
    result = json.loads(target.read_text(encoding="utf8"))
    assert result["protocol"] == plan and result["status"] == "complete"
    assert len(fits) == 8 and all(table == frozen for table, frozen in fits[-2:])
    assert fits[-1][0][study.state_key(with_ball(2), 2)][5][1] == 4
    assert len(setup) == len(set(closed)) == 64
    assert closed == [row["episode_id"] for row in result["episodes"]]
    expected: list[tuple[int, str, str, str, str, int]] = []
    for index, context in enumerate(stages, 1):
        expected.extend(
            (index, context, cue, "train", teacher, 17)
            for cue in cues
            for teacher in ("teacher", "flipped_teacher")
        )
        expected.extend(
            (index, room, cue, "probe_test", method, 23)
            for method in methods
            for room in rooms
            for cue in cues
        )
    for row, reset, item in zip(result["episodes"], setup, expected, strict=True):
        assert (row["stage"], *reset[:3], row["controller"], reset[3]) == item
        assert row["closed"] and row["terminated"] and not row["truncated"]
        color = 2 if row["cue"] == "blue" else 0
        if row["role"] == "train":
            assert row["actions"] == [5, color if row["controller"] == "teacher" else 2 - color]
    work = result["work"]
    assert work["teacher_calls"] == work["training_steps_returned"] == 32
    assert work["policy_calls"] == 96 and work["backups"] == 64
    assert work["steps_attempted"] == work["steps_returned"] == 128
    for i, (stage, context) in enumerate(zip(result["stages"], stages, strict=True), 1):
        assert stage["stage"] == i and stage["context"] == context
        for method in methods:
            metrics = stage["methods"][method]
            retained = {context} if method == "current_only" else set(stages[:i])
            assert metrics["training_backups"] == 8
            assert metrics["entries"] == 4 * len(retained)
            assert metrics["state_actions"] == 6 * len(retained)
            assert metrics["successes"] == 2 * len(retained)
            for room in rooms:
                role = "current" if room == context else "old" if room in stages[:i] else "unseen"
                score = metrics["rooms"][room]
                assert score["role"] == role
                assert score["successes"] == (2 if room in retained else 0)
                assert score["total_return"] == (1.4 if room in retained else -2.0)
    assert result["methods"]["current_only"]["successes"] == 8
    assert result["methods"]["cumulative"]["successes"] == 18
    assert all(arm["training_backups"] == 32 for arm in result["methods"].values())


def test_recurring_refuses_probe_mutation_without_touching_the_trained_table(
    scripted: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitted: list[study.Table] = []
    original_fit = study.fit
    original_greedy = study.greedy

    def capture(traces: list[study.Trace], **options: Any) -> study.Table:
        table = original_fit(traces, **options)
        fitted.append(table)
        return table

    def corrupt(table: study.Table, observation: study.Observation, memory: int | None) -> int:
        action = original_greedy(table, observation, memory)
        if len(scripted[0]) == 5:
            table[study.state_key(observation, memory)][action] = (100.0, 1)
        return action

    monkeypatch.setattr(study, "fit", capture)
    monkeypatch.setattr(study, "greedy", corrupt)
    result = study.run(recurring=True)
    assert result["status"] == "incomplete" and "frozen" in result["reason"]
    assert len(fitted) == 2 and fitted[0] == fitted[1]
    assert fitted[0][study.state_key(with_ball(2), 2)][5][1] == 2
    assert result["work"]["backups"] == 16
    assert len(scripted[0]) == len(scripted[1]) == 10


def test_recurring_charges_partial_fit_at_original_arm_limit(
    scripted: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(study, "BACKUPS_PER_ARM", 10)
    result = study.run(recurring=True)
    assert result["status"] == "incomplete" and "backup limit" in result["reason"]
    assert result["work"]["backups"] == 18
    assert result["methods"]["current_only"]["training_backups"] == 10
    assert result["methods"]["cumulative"]["training_backups"] == 8
    assert len(scripted[0]) == len(scripted[1]) == 20


def test_recurring_closes_failed_probe_and_preserves_paid_prefix(
    scripted: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = study.MiniGridKeyDoor.step

    def fail(episode: Any, action: int) -> Any:
        if scripted[0][-1][2] == "probe_test" and episode.steps == 1:
            raise RuntimeError("scripted probe failure")
        return original(episode, action)

    monkeypatch.setattr(study.MiniGridKeyDoor, "step", fail)
    result = study.run(recurring=True)
    assert result["status"] == "incomplete" and "scripted probe failure" in result["reason"]
    assert len(scripted[0]) == len(scripted[1]) == 5
    last = result["episodes"][-1]
    assert last["closed"] and last["status"] == "incomplete"
    assert last["actions"] == [5, 2] and last["rewards"] == [0.0]
    assert result["work"]["steps_attempted"] == 10 and result["work"]["steps_returned"] == 9
    assert result["work"]["backups"] == 16
    assert result["methods"]["current_only"]["completed_probes"] == 0
    assert result["methods"]["current_only"]["successes"] == 0

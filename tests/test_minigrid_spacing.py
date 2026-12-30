"""Synthetic matched curricula exercise the ordinary one-action GRU path."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import run_minigrid_exit_vision as vision
from scripts import run_minigrid_key_balance as balance
from scripts import run_minigrid_key_reliability as reliability
from scripts import run_minigrid_matched_transfer as transfer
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


@pytest.fixture
def paired(models, monkeypatch):
    batches: dict[int, list[Any]] = {}

    class Policy(study.ReturnGRU):
        def fit(self, episodes, guard, *, balance_colors=False):
            assert balance_colors == (models.index(self) >= 3)
            batches.setdefault(len(episodes), []).append(episodes)
            return super().fit(episodes, guard)

    monkeypatch.setattr(balance, "ReturnGRU", Policy)
    monkeypatch.setattr(balance, "ProcessRssSampler", study.ProcessRssSampler)
    monkeypatch.setattr(balance, "require_torch", study.require_torch)
    return batches


def test_color_balance_shares_training_and_leaves_early_turns_alone(paired, models, tmp_path):
    path = tmp_path / "balance.json"
    assert balance.main(["--describe"]) == 0 and not models
    assert balance.main(["--output", str(path)]) == 0
    with pytest.raises(FileExistsError):
        balance.main(["--output", str(path)])
    report = json.loads(path.read_bytes())
    assert list(paired) == [4, 8, 12, 16]
    assert all(len(b) == 6 and all(data is b[0] for data in b) for b in paired.values())
    assert len(report["training"]) == report["train_work"]["closes_confirmed"] == 16
    assert [s["context"] for s in report["stages"]] == ["A", "B", "C_train", "long_train"]
    for arm in report["arms"].values():
        assert arm["updates"] == arm["updates_attempted"] == 1152
        assert arm["work"]["closes_confirmed"] == len(arm["episodes"]) == 60
        assert arm["work"]["teacher_calls"] == 0
        for seed in (61, 62, 63):
            rows = [r for r in arm["episodes"] if r["model_seed"] == seed]
            assert all(r["role"] == "probe_test" and r["stage"] == 4 for r in rows)
            assert [r["cue"] for r in rows] == ["blue", "red"] * 10
            assert [r["target"] for r in rows[-4:]] == [0, 1, 1, 0]
            assert all(r["early_turn"] and not r["correct_on_time"] for r in rows[8:])
            scores = arm["scores"][str(seed)]
            assert len(scores) == 10 and scores["C_train"]["correct_on_time"] == 2
            assert scores["six_swapped_probe"]["on_time"] == 0


def test_color_balance_rejects_probe_updates(paired, models, monkeypatch):
    policy = balance.ReturnGRU
    monkeypatch.setattr(policy, "digest", lambda self: str((self.seed, self.updates, self.calls)))
    report = balance.run()
    assert report["status"] == "incomplete" and "changed frozen policy" in report["reason"]
    assert all("scores" not in arm for arm in report["arms"].values())
    assert models[0].calls and not any(m.calls for m in models[1:])


def test_on_time_wrong_side_is_separate_from_late_correct_side():
    room = balance.predefined_color_probe_layouts()[1]
    branch = frame((2, 5, 0), (4, 5, 2))
    for actions, on_time, correct in (
        ((0, 2), True, False),
        ((2, 1), False, False),
        ((1, 2), True, True),
    ):
        row = {"cue": "blue"}
        balance._diagnose(((branch, actions[0], 0.0), (frame(), actions[1], 0.0)), row, room)
        assert row["on_time"] is on_time and row["correct_on_time"] is correct


@pytest.fixture
def wide_pair(models, monkeypatch):
    batches: dict[int, list[Any]] = {}

    class Policy(study.ReturnGRU):
        def __init__(self, *, seed, association=False):
            super().__init__(seed=seed)
            self.seed = seed
            self.calls = 0
            self.association = association
            self.parameter_count = 5655 if association else 4647

        def shared_digest(self):
            return str(self.seed)

        def fit(self, episodes, guard, *, balance_colors=False):
            assert balance_colors
            batches.setdefault(len(episodes), []).append(episodes)
            return super().fit(episodes, guard)

        def act(self, obs, hidden):
            assert len(models) == 30 and all(other.updates == 384 for other in models)
            self.calls += 1
            bits = public_features(obs)
            if any(bits[:2]):
                assert hidden is None
                return 2, bits[0]
            if not any(bits[2:4]):
                return 2, hidden
            # Only one fresh seed in one arm handles both cues. Others always turn right.
            if self.seed <= 63 or (self.association and self.seed == 64):
                return int(bits[2] != hidden), hidden
            return 1, hidden

    monkeypatch.setattr(reliability, "ReturnGRU", Policy)
    monkeypatch.setattr(reliability, "ProcessRssSampler", study.ProcessRssSampler)
    monkeypatch.setattr(reliability, "require_torch", study.require_torch)
    return batches


def test_reliability_counts_both_cues_separately_from_timing_and_history(
    wide_pair, models, tmp_path
):
    path = tmp_path / "study.json"
    assert reliability.main(["--describe"]) == 0 and not models
    assert reliability.main(["--output", str(path)]) == 0
    with pytest.raises(FileExistsError):
        reliability.main(["--output", str(path)])
    report = json.loads(path.read_bytes())
    assert report["train_work"]["closes_confirmed"] == 16
    assert list(wide_pair) == [4, 8, 12, 16]
    assert all(len(b) == 30 and all(data is b[0] for data in b) for b in wide_pair.values())
    for name, arm in report["arms"].items():
        assert len(arm["blocks"]) == 5
        assert arm["updates"] == arm["updates_attempted"] == 5760
        assert [s for block in arm["blocks"] for s in block["seeds"]] == list(range(61, 76))
        for block in arm["blocks"]:
            assert block["work"]["closes_confirmed"] == len(block["episodes"]) == 60
            assert block["work"]["teacher_calls"] == 0
            assert all(r["role"] == "probe_test" and r["stage"] == 4 for r in block["episodes"])
        assert arm["historical"]["both_correct"] == arm["historical"]["seed_rooms"] == 9
        fresh = arm["fresh"]
        assert fresh["seed_rooms"] == 36 and fresh["on_time"] == fresh["delayed_episodes"] == 144
        assert fresh["perfect_swapped_seeds"] == ([64] if name == "association" else [])
        assert fresh["both_correct"] == (3 if name == "association" else 0)
        assert fresh["correct_swapped"] == (39 if name == "association" else 36)


def test_mismatched_shared_weights_stop_before_collection(wide_pair, models, monkeypatch):
    monkeypatch.setattr(reliability.ReturnGRU, "shared_digest", lambda self: str(self.association))
    report = reliability.run()
    assert report["status"] == "incomplete" and "unmatched initial" in report["reason"]
    assert report["train_work"]["resets_attempted"] == 0 and not wide_pair


def test_probe_mutation_withholds_both_cohorts_and_retains_work(wide_pair, models, monkeypatch):
    monkeypatch.setattr(
        reliability.ReturnGRU,
        "digest",
        lambda self: str((self.seed, self.updates, self.calls if self.association else 0)),
    )
    report = reliability.run()
    assert report["status"] == "incomplete" and "changed frozen" in report["reason"]
    assert all(
        not {"scores", "historical", "fresh"}.intersection(a) for a in report["arms"].values()
    )
    assert len(report["arms"]["balanced"]["blocks"]) == 5
    assert report["arms"]["association"]["blocks"][0]["work"]["closes_confirmed"] == 20


@pytest.fixture
def matched(models, monkeypatch):
    class Policy(study.ReturnGRU):
        def __init__(self, *, seed, association=False, gru_context=False):
            super().__init__(seed=seed)
            assert association != gru_context
            self.parameter_count = 5655
            self.calls = 0
            self.control = gru_context

        def fit(self, episodes, guard, *, balance_colors=False):
            assert balance_colors
            return super().fit(episodes, guard)

        def act(self, obs, hidden):
            assert len(models) == 24 and all(m.updates == 384 for m in models)
            self.calls += 1
            bits = public_features(obs)
            if any(bits[:2]):
                assert hidden is None
                return 2, bits[0]
            if not any(bits[2:4]):
                return 2, hidden
            return (1 if self.control else int(bits[2] != hidden)), hidden

    monkeypatch.setattr(transfer, "ReturnGRU", Policy)
    monkeypatch.setattr(transfer, "ProcessRssSampler", study.ProcessRssSampler)
    monkeypatch.setattr(transfer, "require_torch", study.require_torch)
    return Policy


def test_capacity_matched_schedule_and_pair_scores(matched, models, tmp_path):
    path = tmp_path / "transfer.json"
    assert transfer.main(["--describe"]) == 0 and not models
    assert transfer.main(["--output", str(path)]) == 0
    with pytest.raises(FileExistsError):
        transfer.main(["--output", str(path)])
    report = json.loads(path.read_bytes())
    assert report["train_work"]["closes_confirmed"] == 16
    arms = report["arms"]
    assert arms["gru_context"]["initial"] == arms["association"]["initial"]
    for name, arm in arms.items():
        assert arm["updates"] == arm["updates_attempted"] == 4608
        assert list(map(int, arm["probes"])) == list(range(64, 76))
        for seed, probe in arm["probes"].items():
            rows = probe["episodes"]
            assert len(rows) == probe["work"]["closes_confirmed"] == 40
            assert probe["work"]["teacher_calls"] == 0
            assert all(r["stage"] == 4 and r["role"] == "probe_test" for r in rows)
            assert [r["cue"] for r in rows] == ["blue", "red"] * 20
            for group in transfer.CONDITIONS:
                score = arm["scores"][seed][group]
                assert score["on_time"] == 4
                assert score["both_correct"] == (0 if name == "gru_context" else 2)
                assert score["successes"] == (2 if name == "gru_context" else 4)
            rows[-1].update(terminated=True, truncated=True, total_return=0.1)
            assert transfer._scores(rows)["right"]["timeouts"] == 0


def test_changed_capacity_stops_before_training(matched, monkeypatch):
    init = matched.__init__

    def changed(self, **kw):
        init(self, **kw)
        if self.control:
            self.parameter_count -= 1

    monkeypatch.setattr(matched, "__init__", changed)
    report = transfer.run()
    assert report["status"] == "incomplete" and "capacity" in report["reason"]
    assert report["train_work"]["resets_attempted"] == 0


def test_post_pickup_orientation_is_separate_from_turn_choice():
    room = transfer.ROOMS[0]
    for after, realigned in ((1, True), (0, False), (2, False)):
        row = {"cue": "blue", "actions": [0, 3, after]}
        transfer._diagnose(
            (
                (frame((2, 5, 2), (4, 5, 0)), 0, 0.0),
                (frame(), 3, 0.0),
                (frame((3, 5, 2)), after, 0.0),
            ),
            row,
            room,
        )
        assert row["correct_on_time"] and row["held_key"]
        assert row["realigned"] is realigned
        assert row["feature_masks"] == [36, 0, 256]


@pytest.fixture
def exit_study(models, monkeypatch):
    heads = []

    class Base(study.ReturnGRU):
        def __init__(self, *, seed, association=False):
            assert association
            super().__init__(seed=seed)

        def fit(self, episodes, guard, *, balance_colors=False):
            assert balance_colors
            return super().fit(episodes, guard)

    class Head:
        updates = updates_attempted = calls = 0

        def __init__(self, policy, *, seed, rich):
            self.policy = policy
            self.rich = rich
            heads.append(self)

        def digest(self):
            return str((self.policy.digest(), self.updates))

        def fit(self, data, guard):
            assert len(data) == 24 and all(e[-1][-1] == 0.5 for e in data)
            assert all(m.updates == 384 for m in models)
            assert not any(h.calls for h in heads)
            self.data = data
            self.updates = self.updates_attempted = 192
            return dict(updates=192, transitions=sum(map(len, data)))

        def act(self, obs, hidden):
            assert len(heads) == 24 and all(h.updates == 192 for h in heads)
            self.calls += 1
            return 2, None

    monkeypatch.setattr(vision, "ReturnGRU", Base)
    monkeypatch.setattr(vision, "ExitVision", Head)
    monkeypatch.setattr(vision, "ProcessRssSampler", study.ProcessRssSampler)
    monkeypatch.setattr(vision, "require_torch", study.require_torch)
    return heads


def test_exit_replay_is_shared_and_probes_never_use_teacher(exit_study, models, tmp_path):
    path = tmp_path / "vision.json"
    assert vision.main(["--describe"]) == 0 and not models
    assert vision.main(["--output", str(path)]) == 0
    with pytest.raises(FileExistsError):
        vision.main(["--output", str(path)])
    report = json.loads(path.read_bytes())
    assert (
        report["train_work"]["closes_confirmed"] == report["shifted_work"]["closes_confirmed"] == 16
    )
    assert report["base_updates"] == report["base_attempted"] == 4608
    assert all(head.data is exit_study[0].data for head in exit_study)
    assert all(row["role"] == "train" for row in report["shifted"])
    for arm in report["arms"].values():
        assert arm["updates"] == arm["updates_attempted"] == 2304
        assert len(arm["probes"]) == 12
        for seed, probe in arm["probes"].items():
            assert probe["work"]["teacher_calls"] == 0
            assert len(probe["episodes"]) == probe["work"]["closes_confirmed"] == 64
            assert all(
                row["role"] == "probe_test" and set(row["actions"]) == {2}
                for row in probe["episodes"]
            )
            assert all(s["on_time"] == 0 for s in arm["scores"][seed].values())


def test_exit_probe_mutation_withholds_scores(exit_study, monkeypatch):
    monkeypatch.setattr(
        vision.ExitVision, "digest", lambda self: str((self.policy.digest(), self.calls))
    )
    report = vision.run()
    assert report["status"] == "incomplete" and "changed frozen" in report["reason"]
    assert all("scores" not in arm for arm in report["arms"].values())
    assert report["arms"]["masked"]["probes"][64]["work"]["closes_confirmed"] == 64

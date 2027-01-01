"""Scripted recurrence, sampled TRAIN, probe isolation and interrupted work."""

from collections import Counter
import json
from types import SimpleNamespace

import pytest

from scripts import run_minigrid_on_policy as study
from src.adapters import minigrid_reward_collection as collection
from test_minigrid_recurrent_transfer import Episode, Policy, Teacher
from test_minigrid_reward_collection import Environment, Source


class Warm(Policy):
    parameter_count = 4647

    def __init__(self, *, seed):
        super().__init__()
        self.seed = seed

    def digest(self):
        return str((self.seed, self.updates))


class Fork(Source):
    drift = False

    def __init__(self, warm, *, learn):
        super().__init__({})
        self.learn = learn
        self.initial = warm.digest()
        self.updates_attempted = self.updates = 0

    def digest(self):
        return self.initial if not self.learn or not self.updates else str(self.updates)

    def update(self, episode, behavior, guard):
        assert episode.role == "train"
        assert episode.context in ("A", "B", "C_train")
        assert episode.termination in ("terminal", "truncated")
        assert behavior["moment"] == self.updates
        guard()
        self.updates_attempted += 1
        self.updates += 1
        self.state["moment"] = self.updates
        return dict(loss=0.0, grad_norm=0.0)

    def act(self, obs, hidden):
        if self.drift:
            self.state["moment"] = self.updates + 1
        return 1, None

    def snapshot_state(self):
        self.state.setdefault("moment", 0)
        return dict(moment=self.state["moment"])

    def start_episode(self):
        self.state = self.snapshot_state()
        return super().start_episode()


@pytest.fixture
def scripted(monkeypatch):
    work: study.Row = {}
    monkeypatch.setattr(study.base, "MiniGridKeyDoor", Episode)
    monkeypatch.setattr(study.base, "CueKeyDoorTeacher", Teacher)
    monkeypatch.setattr(collection, "MiniGridKeyDoor", Environment)
    monkeypatch.setattr(Environment, "work", work, raising=False)
    monkeypatch.setattr(collection, "_same_state", lambda a, b: a == b)
    monkeypatch.setattr(study, "ReturnGRU", Warm)
    monkeypatch.setattr(study, "OnPolicyGRU", Fork)
    monkeypatch.setattr(study, "require_torch", lambda: SimpleNamespace(get_num_threads=lambda: 1))
    sampler = study.ProcessRssSampler
    monkeypatch.setattr(
        study, "ProcessRssSampler", lambda **kw: sampler(read_rss_bytes=lambda: 4096, **kw)
    )
    return work


def test_description_and_exclusive_output_without_opening_rooms(tmp_path, capsys):
    assert study.main(["--describe"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["stages"] == ["A", "B", "C_train", "A"]
    assert info["limits"]["resets"] == 4 + 4 * 2 * (4 * 16 + 34) == 788
    assert info["limits"]["steps"] == 788 * 16
    target = tmp_path / "kept.json"
    target.write_bytes(b"kept")
    with pytest.raises(FileExistsError):
        study.main(["--output", str(target)])
    assert target.read_bytes() == b"kept"


def test_identical_paired_sampling_and_separate_old_room_denominators(scripted):
    report = study.run()
    assert report["status"] == "complete", report.get("reason")
    assert len(json.dumps(report, allow_nan=False)) < study.MAX_REPORT
    assert [r["seed"] for r in report["runs"]] == [76, 77, 78, 79]
    assert [(r["context"], r["cue"], r["controller"]) for r in report["demos"]] == [
        ("A", c, t) for c in ("blue", "red") for t in ("teacher", "flipped_teacher")
    ]
    assert len(scripted["environments"]) == 512
    ids: set[str] = set()
    for run in report["runs"]:
        assert run["warm_attempted"] == run["warm_updates"] == 96
        arms = run["arms"]
        for arm in arms.values():
            assert arm["initial"] == run["warm"]
            assert arm["updates"] == arm["updates_attempted"] == 64
            assert [r["context"] for r in arm["train"]] == [
                c for c in ("A", "B", "C_train", "A") for _ in range(16)
            ]
            assert [r["cue"] for r in arm["train"]] == ["blue", "red"] * 32
            ids.update(r["episode_id"] for r in arm["train"])
            assert all(r["role"] == "probe_test" and r["closed"] for r in arm["probes"])
            assert Counter(r["group"] for r in arm["probes"]) == dict(
                initial=6, current=8, old=10, unseen=6, E=2, F=2
            )
            assert all(r["stage"] == 4 for r in arm["probes"] if r["group"] in ("E", "F"))
        for left, right in zip(arms["frozen"]["train"], arms["reinforce"]["train"], strict=True):
            assert left["uniforms"] == right["uniforms"]
            assert left["actions"] == right["actions"]
            assert left["weights_after"] == run["warm"] != right["weights_after"]
    assert len(ids) == 512
    assert report["scores"]["reinforce"]["probes"]["old"]["episodes"] == 40


@pytest.mark.parametrize("fault", ["step_error", "close_error", "readback_error"])
def test_interrupted_collection_keeps_work_and_no_scores(scripted, fault):
    scripted[fault] = True
    report = study.run()
    assert report["status"] == "incomplete" and "scores" not in report
    arm = report["runs"][0]["arms"]["frozen"]
    assert arm["updates_attempted"] == arm["updates"] == 0
    (row,) = arm["train"]
    assert row["collection"] == "failed"
    assert row["work"]["close_calls_attempted"] == 1
    assert len(scripted["environments"]) == 1


def test_probe_drift_stops_before_first_reward_draw(scripted, monkeypatch):
    monkeypatch.setattr(Fork, "drift", True)
    report = study.run()
    assert report["status"] == "incomplete" and "scores" not in report
    assert "evaluation changed" in report["reason"]
    assert "environments" not in scripted


def test_actual_policy_and_collector_share_one_synthetic_trajectory(torch, monkeypatch):
    monkeypatch.setattr(collection, "MiniGridKeyDoor", Environment)
    monkeypatch.setattr(Environment, "work", {}, raising=False)
    model = study.OnPolicyGRU(study.ReturnGRU(), learn=True)
    row: study.Row = dict(seed=1, stage=1, index=0, cue="blue", episode_id="synthetic")
    study._collect(model, study.predefined_layouts()[0], row, lambda: None)
    assert model.updates == 1 and row["closed"] and row["update"]["grad_norm"] > 0
    assert len(row["probabilities"]) == len(row["actions"]) == len(row["rewards"]) == 2

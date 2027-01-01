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


def test_color_schedule_pairs_every_seed_and_reuses_only_validated_a(scripted, monkeypatch):
    fits = []
    checked = []

    def validate(rows, demos):
        assert len(rows) == len(demos) == 4
        assert all(r["context"] == "A" and r["role"] == "train" for r in rows)
        checked.append(demos)
        return {"episodes": 4}

    class ColorWarm(Warm):
        def fit(self, episodes, guard, *, balance_colors=False):
            assert len(checked) == 1 and episodes is checked[0]
            fits.append((self.seed, balance_colors))
            self.exchanged = balance_colors
            return super().fit(episodes, guard)

        def digest(self):
            return super().digest() + ("-exchanged" if getattr(self, "exchanged", False) else "")

    monkeypatch.setattr(study, "ReturnGRU", ColorWarm)
    monkeypatch.setattr(study, "validate_sources", validate)
    result = study.run(color_exchange=True)
    assert result["status"] == "complete", result.get("reason")
    assert result["sources"] == {"episodes": 4}
    assert len(json.dumps(result, allow_nan=False)) < study.MAX_REPORT
    info = result["protocol"]
    assert info["study"] == "R4.2-713" and info["models"] == (80, 81, 82, 83)
    assert info["limits"]["resets"] == 4 + 16 * 98 == 1572
    assert info["limits"]["steps"] == 1572 * 16
    assert info["limits"]["warm_updates"] == 8 * 96
    assert info["limits"]["reward_steps"] == len(scripted["environments"]) == 1024
    assert fits == [(s, b) for s in info["models"] for b in (False, True)]
    ids = set()
    for plain, other in zip(result["runs"][::2], result["runs"][1::2], strict=True):
        assert plain["initial"] == other["initial"]
        assert plain["warm"] != other["warm"]
        assert (plain["warmup"], other["warmup"]) == ("ordinary", "exchanged")
        for rec in (plain, other):
            assert rec["warm_updates"] == rec["warm_attempted"] == 96
            for name, arm in rec["arms"].items():
                assert arm["initial"] == rec["warm"]
                assert arm["updates"] == arm["updates_attempted"] == 64
                assert len(arm["probes"]) == 34
                ref = plain["arms"]["frozen"]["train"]
                for row, control in zip(arm["train"], ref, strict=True):
                    assert row["uniforms"] == control["uniforms"]
                    ids.add(row["episode_id"])
                score = result["scores"][rec["warmup"]][name]
                assert score["probes"]["old"]["episodes"] == 40
                assert [s["episodes"] for s in score["train"]] == [64] * 4
    assert len(ids) == 1024


def test_crossed_rejects_invalid_sources_before_fitting(scripted):
    result = study.run(color_exchange=True)
    assert result["status"] == "incomplete" and "scores" not in result
    assert "receipt" in result["reason"]
    assert not result["runs"] and "environments" not in scripted


def test_interruption_in_second_fit_retains_first_control(scripted, monkeypatch):
    class Broken(Warm):
        def fit(self, episodes, guard, *, balance_colors=False):
            if balance_colors:
                self.updates_attempted += 1
                raise ValueError("exchange failure")
            return super().fit(episodes, guard)

    monkeypatch.setattr(study, "ReturnGRU", Broken)
    monkeypatch.setattr(study, "validate_sources", lambda *_: {})
    result = study.run(color_exchange=True)
    assert result["status"] == "incomplete" and "scores" not in result
    assert "exchange failure" in result["reason"]
    first, second = result["runs"]
    assert first["arms"]["reinforce"]["updates"] == 64
    assert second["warm_attempted"] == 1 and second["warm_updates"] == 0
    assert not second["arms"] and len(scripted["environments"]) == 128


def test_matched_history_exercises_both_policies_with_the_same_validated_fit(scripted, monkeypatch):
    fits = []
    checked = []
    forks = []

    def validate(rows, demos):
        checked.append(demos)
        return {"episodes": len(demos)}

    class Residual(Warm):
        parameter_count = 5655

        def __init__(self, *, seed, association, gru_context):
            super().__init__(seed=seed)
            assert association != gru_context
            self.history = "association" if association else "gru_context"

        def fit(self, episodes, guard, *, balance_colors=False):
            assert len(checked) == 1 and checked[0] is episodes and balance_colors is True
            fits.append((self.seed, self.history))
            return super().fit(episodes, guard)

    class Paired(Fork):
        def __init__(self, warm, *, learn, history):
            assert history == warm.history
            forks.append((warm.seed, history, learn))
            super().__init__(warm, learn=learn)

    monkeypatch.setattr(study, "validate_sources", validate)
    monkeypatch.setattr(study, "ReturnGRU", Residual)
    monkeypatch.setattr(study, "OnPolicyGRU", Paired)
    report = study.run(matched_history=True)
    assert report["status"] == "complete", report.get("reason")
    info = report["protocol"]
    assert info["study"] == "R4.2-733" and info["parameters"] == 5655
    assert tuple(info["histories"]) == ("gru_context", "association")
    assert "warmups" not in info and info["models"] == (84, 85, 86, 87)
    assert fits == [(s, h) for s in info["models"] for h in info["histories"]]
    assert forks == [(s, h, l) for s, h in fits for l in (False, True)]
    assert len(scripted["environments"]) == info["limits"]["reward_steps"] == 1024
    assert len(json.dumps(report, allow_nan=False)) < study.MAX_REPORT
    ids = set()
    for control, memory in zip(report["runs"][::2], report["runs"][1::2], strict=True):
        assert control["initial"] == memory["initial"]
        for r in (control, memory):
            for name, a in r["arms"].items():
                assert a["updates"] == 64 and a["history"] == r["history"]
                assert report["scores"][r["history"]][name]["joint_return_seeds"] == []
                for t, ref in zip(a["train"], control["arms"]["frozen"]["train"], strict=True):
                    assert t["uniforms"] == ref["uniforms"]
                    ids.add(t["episode_id"])
    assert len(ids) == 1024
    # Prove the primary endpoint requires all four wins in a single seed and arm.
    probes = report["runs"][0]["arms"]["reinforce"]["probes"]
    final = [p for p in probes if p["stage"] == 4 and p["context"] in ("A", "C_train")]
    for p in final:
        p["total_return"] = 0.5
    score = study._history_scores(report["runs"])
    assert score["gru_context"]["reinforce"]["joint_return_seeds"] == [84]
    assert score["association"]["reinforce"]["joint_return_seeds"] == []
    final[0]["total_return"] = 0.0
    assert (
        study._history_scores(report["runs"])["gru_context"]["reinforce"]["joint_return_seeds"]
        == []
    )
    final[0]["cue"] = final[1]["cue"]
    with pytest.raises(ValueError, match="endpoint"):
        study._history_scores(report["runs"])


def test_matched_history_is_opt_in_and_audits_before_training(scripted, capsys):
    with pytest.raises(SystemExit):
        study.main(["--matched-history", "--color-exchange", "--describe"])
    with pytest.raises(ValueError):
        study.run(matched_history=True, color_exchange=True)
    with pytest.raises(ValueError):
        study.describe(matched_history=1)  # type: ignore[arg-type]  # nonboolean input
    assert study.main(["--matched-history", "--describe"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["limits"]["steps"] == 1572 * 16
    assert info["limits"]["warm_updates"] == 768
    report = study.run(matched_history=True)
    assert report["status"] == "incomplete" and "scores" not in report
    assert "receipt" in report["reason"] and not report["runs"]
    assert "environments" not in scripted

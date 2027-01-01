"""Tiny scripted actors and clock handshakes, with no BP trial or real cadence."""

import json
from threading import Condition, current_thread, local

import numpy as np
import pytest

from scripts import run_scheduled_feedback as pilot
from scripts import scheduled_feedback_window as win
from scripted_process_memory import scripted_rss_sampler
from src.core.learner_ports import TrainingDiagnostic


class Scripted:
    def __init__(self, state=0):
        self.state = state

    def snapshot_state(self):
        return self.state

    def restore_state(self, state):
        self.state = state

    def fork(self):
        return Scripted(self.state)

    def train_batch(self, features, targets):
        self.state = 1 if targets[3, 0] else -1
        return TrainingDiagnostic("scripted", 0.0)

    def predict(self, x):
        return (0.5 + 0.2 * np.sign(x[:, 0]) + 0.4 * self.state * np.sign(x[:, 1]))[:, None]


class Pace:
    """Move the writer through virtual slots only after the due reads have returned."""

    def __init__(self):
        self.time = 0
        self.origin = 0
        self.worker = local()
        self.cv = Condition()
        self.done = 0
        self.failed = False

    def now(self):
        if current_thread().name == "pilot-reader":
            return getattr(self.worker, "time", self.origin - 100 * win.MS)
        return self.time

    def wait(self, stop, ns):
        with self.cv:
            if current_thread().name == "pilot-reader":
                due = self.now() + ns
                if not self.cv.wait_for(lambda: self.time >= due or stop.is_set(), timeout=1):
                    raise RuntimeError("scripted reader stalled")
                self.worker.time = due
            else:
                self.time += ns
                self.cv.notify_all()
                expected = min(win.SLOTS, 1 + (self.time - self.origin) // win.PERIOD)
                if not self.cv.wait_for(lambda: self.done >= expected or self.failed, timeout=1):
                    raise RuntimeError("scripted writer stalled")


@pytest.fixture
def tiny(monkeypatch):
    pace = Pace()

    class Reader(win.ScheduledReader):
        def __init__(self, schedule, **kwargs):
            super().__init__(schedule, **kwargs)
            pace.origin = schedule.origin_ns
            pace.done = 0

        def run(self, shared, features, *, verify):
            def observed(index, result):
                ok = verify(index, result)
                with pace.cv:
                    pace.done += 1
                    pace.cv.notify_all()
                return ok

            try:
                return super().run(shared, features, verify=observed)
            except BaseException:
                with pace.cv:
                    pace.failed = True
                    pace.cv.notify_all()
                raise

        def cancel(self):
            super().cancel()
            with pace.cv:
                pace.cv.notify_all()

    for name in pilot.THREADS:
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(win, "new_source", Scripted)
    monkeypatch.setattr(win, "Pace", lambda: pace)
    monkeypatch.setattr(win, "ScheduledReader", Reader)
    monkeypatch.setattr(win, "PACKETS", 2)
    monkeypatch.setattr(win, "GUARD_EVERY", 1)
    monkeypatch.setattr(win, "SLOTS", 5)
    monkeypatch.setattr(win, "PERIOD", 15 * win.SECOND)
    monkeypatch.setattr(pilot, "ProcessRssSampler", scripted_rss_sampler)
    original = win.labels

    def invented(i, adverse):
        return original(17 if i == 1 else 2, adverse)

    monkeypatch.setattr(win, "labels", invented)
    return pace


def test_plan_does_not_construct_models_or_open_streams(monkeypatch):
    monkeypatch.setattr(win, "new_source", lambda: pytest.fail("unplanned model"))
    plan = pilot.describe()
    assert plan["order"] == ["clean", "adverse"]
    limits = plan["limits_per_arm"]
    assert limits["scheduled_reads"] == 3000 and limits["updates"] == 128
    assert limits["decisions"] == 384 and limits["guard_calls"] == 64
    for i, flipped in ((11, 1), (16, 0), (17, 2), (48, 2), (49, 0), (55, 1)):
        assert np.count_nonzero(win.labels(i, True) != win.labels(i, False)) == flipped


def test_two_arms_recovery_and_real_rollback_on_fake_clock(tiny, tmp_path, monkeypatch):
    path = tmp_path / "tiny.json"
    code = pilot.main(["--output", str(path)])
    report = json.loads(path.read_bytes())
    assert code == 0, report
    clean, adverse = report["arms"]
    assert [g["decision"] for g in adverse["guards"]] == ["rejected", "accepted"]
    assert clean["guards"][0]["discarded"]
    assert report["scores"]["adverse"]["recovery"]["first_subsequent_pass"] == 2
    for arm in report["arms"]:
        assert arm["joined"] and not arm["live_worker"]
        assert arm["updates"] == arm["progress"]["native_completions"] == 2
        assert len(arm["native"]) == 2
        assert arm["guard_calls"] == dict(attempted=8, returned=8)
        assert [
            arm["prediction_calls"][k]["attempted"]
            for k in ("live", "guard", "fingerprint", "endpoint")
        ] == [5, 8, 2, 4]
        assert len(arm["growth"]) == 4
        assert arm["stable_reads"] == dict(before=1, during=3, after=1)
        assert arm["publication"]["generation"] == 1 and arm["rollback_generation"] == 2
        assert arm["latency"]["overlapping_service"]["count"] == 0
        assert [r["actor_version"] for r in arm["reads"]] == [win.BASE] + [win.NEW] * 3 + [win.BASE]
        assert [r["observed"] for r in arm["packets"]] == [0, 16]
        assert [r["arrived"] for r in arm["packets"]] == [2, 20]
        tasks = report["scores"][arm["name"]]["tasks"]
        assert tasks["initial"] == tasks["final"]
        assert tasks["candidate"] == tasks["deployed"] != tasks["initial"]
        endpoints = [p for p in arm["phases"] if p["name"] == "endpoint"]
        assert len(endpoints) == 4 and all(p["start_ns"] >= adverse["ended_ns"] for p in endpoints)
    monkeypatch.setattr(pilot, "_run", lambda: pytest.fail("repeated work"))
    with pytest.raises(SystemExit):
        pilot.main(["--output", str(path)])


def test_rejected_final_is_an_unchanged_actor_not_a_rollback(tiny, monkeypatch):
    labels = win.labels
    monkeypatch.setattr(win, "labels", lambda i, adverse: labels(1, True))
    data, ok = pilot._run()
    assert ok
    report = json.loads(data)
    for arm in report["arms"]:
        assert arm["publication"] is None and "rollback_generation" not in arm
        assert all(r["actor_version"] == win.BASE for r in arm["reads"])
        scores = report["scores"][arm["name"]]
        assert not scores["recovery"]["rollback_verified"]
        assert scores["tasks"]["candidate"] != scores["tasks"]["deployed"]
        assert scores["tasks"]["initial"] == scores["tasks"]["deployed"]


def test_later_opportunity_only_after_ordinary_gate_refusal(tiny, monkeypatch):
    act = win.Arm._act

    def gated(self, row, tick, ready):
        if tick == 2:
            with self.gate.serving():
                return act(self, row, tick, ready)
        return act(self, row, tick, ready)

    monkeypatch.setattr(win.Arm, "_act", gated)
    data, ok = pilot._run()
    assert ok
    for arm in json.loads(data)["arms"]:
        assert arm["sharing"]["deferrals"] == [["serving_active", 1]]
        rows = arm["packets"][0]["decisions"]
        assert [d["observation"]["tick"] for d in rows] == [0, 2, 6]
        assert rows[1]["poll"]["training"]["deferred_reason"] == "serving_active"
        assert rows[2]["poll"]["training"]["updates"][0]["applied_at"] == 6
        assert arm["progress"]["decisions_returned"] == 5


@pytest.mark.parametrize("fault", ["reader", "train", "rollback", "endpoint"])
def test_failures_keep_work_and_suppress_outcomes(tiny, monkeypatch, fault):
    predict = Scripted.predict

    def broken(self, x):
        if (fault == "reader" and current_thread().name == "pilot-reader") or (
            fault == "endpoint" and len(x) == 8
        ):
            raise RuntimeError("scripted read failure")
        return predict(self, x)

    monkeypatch.setattr(Scripted, "predict", broken)

    def fail(*args):
        raise RuntimeError("scripted failure")

    if fault == "train":
        monkeypatch.setattr(Scripted, "train_batch", fail)
    if fault == "rollback":
        from src.app.serving_promotion import ServingPromotionController

        monkeypatch.setattr(ServingPromotionController, "rollback", fail)
    data, ok = pilot._run()
    result = json.loads(data)
    assert not ok and result["status"] == "incomplete" and "scores" not in result
    assert len(result["arms"]) == (2 if fault == "endpoint" else 1)
    arm = result["arms"][0]
    assert "latency" not in arm and not arm["live_worker"]
    if fault == "train":
        assert arm["progress"]["native_attempts"] == 1 and arm["updates"] == 0
        assert len(arm["native"]) == 1 and not arm["native"][0]["completed"]
    elif fault == "reader":
        assert len(arm["reads"]) == 1 and not arm["reads"][0]["returned"]
    else:
        assert arm["updates"] == 2
        last = arm["phases"][-1]
        assert last["name"] == fault and not last["returned"] and "end_ns" in last


def test_still_deferred_packet_refuses_a_third_opportunity(tiny, monkeypatch):
    real = win.Arm._act

    def denied(self, row, tick, ready):
        with self.gate.serving():
            return real(self, row, tick, ready)

    monkeypatch.setattr(win.Arm, "_act", denied)
    data, ok = pilot._run()
    report = json.loads(data)
    assert not ok and "scores" not in report
    (arm,) = report["arms"]
    assert arm["sharing"]["deferrals"] == [["serving_active", 2]]
    assert arm["progress"]["decisions_attempted"] == 3
    assert arm["updates"] == 0 and not arm["native"]


def test_never_claim_a_join_from_a_timed_out_worker(tiny, monkeypatch):
    class Stalled:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def join(self, timeout):
            assert 0 <= timeout <= 2

        def is_alive(self):
            return True

    monkeypatch.setattr(win, "Thread", Stalled)
    monkeypatch.setattr(win.Arm, "_writer", lambda self: (_ for _ in ()).throw(RuntimeError()))
    data, ok = pilot._run()
    report = json.loads(data)
    assert not ok and "scores" not in report
    (arm,) = report["arms"]
    assert arm["live_worker"] and arm["unreturned_work_unknown"] and not arm["joined"]
    assert arm["prediction_calls"]["live"]["attempted"] is None


def test_unencodable_application_detail_cannot_publish_scores(tiny, monkeypatch):
    real = win.Arm.retain

    def damaged(self):
        real(self)
        self.row["packets"][0]["unencodable"] = object()

    monkeypatch.setattr(win.Arm, "retain", damaged)
    data, ok = pilot._run()
    report = json.loads(data)
    assert not ok and report["detail_omitted"] and "scores" not in report
    assert len(data) <= pilot.LIMIT
    assert all(
        a["updates"] == 2 and a["prediction_calls"]["endpoint"]["returned"] == 4
        for a in report["arms"]
    )

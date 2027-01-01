"""Scripted witnesses only. No BP construction, study rows or numerical experiment."""

from copy import deepcopy
from dataclasses import replace
from itertools import count
import json

import numpy as np
import pytest

from scripts import controller_shift_packets as data
from scripts import controller_shift_window as window
from scripts import run_controller_shift as study
from src.core.controller_objective import ControllerMeasures
from src.core.learner_ports import TrainingDiagnostic
from src.shared.process_memory import ProcessRssSampler


class LiteralLearner:
    """A single integer counter. One update turns on the second lookup."""

    def __init__(self):
        self._learning_rate = window.RATE
        self.steps = 0

    def fork(self):
        return deepcopy(self)

    def snapshot_state(self):
        return dict(steps=self.steps)

    def restore_state(self, state):
        self.steps = state["steps"]

    def train_batch(self, features, targets):
        self.steps += 1
        return TrainingDiagnostic("scripted_counter", 0.0)

    def predict(self, features):
        choose_new = (np.abs(features[:, 1]) > 2) & (self.steps > 0)
        values = np.where(choose_new, features[:, 1], features[:, 0])
        return (values[:, None] > 0).astype(np.float64)


def _scripted_examples(slot, offset, old, new):
    i = np.arange(old + new)
    y = (i % 2).astype(np.float64)[:, None]
    token = (2 * y[:, 0] - 1) * (1000 + 200 * slot + offset + i)
    x = np.column_stack((token, np.ones(len(i))))
    x[old:] = x[old:, ::-1].copy()
    return x, y


@pytest.fixture
def scripted(monkeypatch):
    source = LiteralLearner()
    monkeypatch.setattr(study, "new_source", lambda: source)
    monkeypatch.setattr(data, "_examples", _scripted_examples)
    ticks = count()

    def sample():
        return ProcessRssSampler(read_rss_bytes=lambda: 4096)

    for module in (study, window):
        monkeypatch.setattr(module, "perf_counter", lambda: next(ticks) / 100_000)
        monkeypatch.setattr(module, "ProcessRssSampler", sample)
    return source


def test_description_needs_no_owner_or_payload(monkeypatch, capsys):
    monkeypatch.setattr(study, "new_source", lambda: pytest.fail("source opened"))
    monkeypatch.setattr(data, "_examples", lambda *args: pytest.fail("study data opened"))
    assert study.main(["--describe"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan["scenarios"]) == 12
    assert plan["limits"]["wake_updates"] == 322


def test_collision_does_not_start_work(tmp_path, monkeypatch):
    path = tmp_path / "preserved.json"
    path.write_bytes(b"preserved")
    monkeypatch.setattr(study, "run", lambda: pytest.fail("paid work started"))
    with pytest.raises(SystemExit):
        study.main(["--output", str(path)])
    assert path.read_bytes() == b"preserved"


def test_declared_factors_cross_and_all_application_rows_are_disjoint(scripted):
    def max_step(case):
        return max(abs(a - b) for a, b in zip(case.new_counts, case.new_counts[1:]))

    assert [max_step(c) for c in (data.TRAIN, data.VALIDATION)] == [0, 2]
    factors = set()
    seen: set[tuple] = set()
    for case in (*data.FIT, data.TRAIN, data.VALIDATION, *data.CELLS):
        if case in data.CELLS:
            returns = sum(a > 4 >= b for a, b in zip(case.new_counts, case.new_counts[1:]))
            factors.add((returns, max_step(case), case.flips[0]))
            assert sum(case.new_counts) == 64 and len(case.new_counts) == 16
        for packet, flips in zip(data.packets(case), case.flips, strict=True):
            x = packet.features
            signs = x[np.arange(8), np.abs(x).argmax(axis=1)] > 0
            assert np.count_nonzero(signs != packet.targets[:, 0]) == flips
            rows = set(map(tuple, x))
            assert len(rows) == 8 and not rows & seen
            seen.update(rows)
        outcomes = set(map(tuple, data.endpoints(case)[0]))
        assert len(outcomes) == 32 and not outcomes & seen
        seen.update(outcomes)
    assert factors == {(r, d, n) for r in (1, 2) for d in (4, 8) for n in (1, 2)}


def test_scripted_pipeline_freezes_and_finishes_before_readout(scripted, monkeypatch, tmp_path):
    phases: list[str] = []
    apply, endpoints = window.ShiftWindows.apply, window.endpoints

    def record(self, case, arm, policy):
        if case in data.CELLS:
            assert "freeze" in self.report and "fit" in self.report
            assert not any(k == "readout" for k in phases)
        result = apply(self, case, arm, policy)
        phases.append("application")
        return result

    def open_endpoint(case):
        if case in data.CELLS:
            assert phases.count("application") == 24
            phases.append("readout")
        return endpoints(case)

    monkeypatch.setattr(window.ShiftWindows, "apply", record)
    monkeypatch.setattr(window, "endpoints", open_endpoint)
    path = tmp_path / "scripted.json"
    status = study.main(["--output", str(path)])
    report = json.loads(path.read_text())
    assert status == 0, report.get("error")
    assert 0 < path.stat().st_size <= study.REPORT_BYTES
    assert scripted.steps == 0
    assert phases == ["application"] * 24 + ["readout"] * 16
    assert report["fit_work"]["discarded_trials"] == 4
    final = report["sealed_trial"]
    assert final["policy"] == report["freeze"]["protocol"]["policy"]
    assert final["started_at"] >= report["freeze"]["frozen_at"]
    assert final["started_at"] < final["labels_arrived_at"] < final["completed_at"]
    assert report["fit"]["choices"]["mistakes"] == "wake1"
    assert [r["feedback"]["mistakes"] for r in report["contexts"]] == [0, 4]
    windows = report["windows"]
    assert [s["case"] for s in windows[:8]] == [
        "clean",
        "clean",
        "mistakes",
        "mistakes",
        "train",
        "train",
        "validation",
        "validation",
    ]
    assert [s["updates"] for s in windows[:4]] == [0, 1, 0, 1]
    assert sum(len(s["receipt"]["decisions"]) for s in windows) == 348
    assert sum(s["updates"] for s in windows) <= 322
    assert sum(s["outcome_work"]["returned_rows"] for s in windows) == 1536
    assert sum(s["receipt"]["ready_feedback"]["prediction_calls_completed"] for s in windows) == 324
    assert [r["arm"] for r in windows[8::2]].count("reference") == 4
    selected = report["selection"]["selected_index"]
    candidates = report["selection"]["candidates"]
    assert selected == max(
        range(2), key=lambda i: candidates[i]["development"][1]["utility"]["value"]
    )
    assert sorted(c["attempts"] for c in candidates) == [2, 3]
    for row in windows[8:]:
        if row["arm"] == "reference":
            assert row["receipt"]["policy"] == candidates[selected]["policy"]
        assert row["receipt"]["replay_examples"] == 0
        assert (
            row["updates"]
            + len(row["receipt"]["acknowledged_experiences"])
            + row["receipt"]["pending_unapplied"]
            == 16
        )
    assert len(report["scores"]["cells"]) == 8
    for arm in ("learned", "reference"):
        scored = report["scores"]["aggregate"][arm]
        assert scored["measures"]["new_count"] == 128
        assert scored["measures"]["peak_rss_bytes"] == 4096
        assert scored["measures"]["execution_seconds"] == pytest.approx(
            sum(
                row[phase]["seconds"]
                for row in windows
                if row["arm"] == arm
                for phase in ("application", "readout")
            )
        )


@pytest.mark.parametrize("field", ["steps", "_learning_rate"])
def test_stale_base_stops_before_next_arm(scripted, monkeypatch, field):
    original = window.ShiftWindows.apply

    def change(self, *args):
        saved = original(self, *args)
        setattr(scripted, field, 100)
        return saved

    monkeypatch.setattr(window.ShiftWindows, "apply", change)
    report = study.run()
    assert report["status"] == "incomplete" and "scores" not in report
    assert report["fit_progress"] == dict(attempts=1, completed=0, stopped=True)
    assert len(report["windows"]) == 1 and "source" in report["error"]


def test_paid_failure_keeps_progress_and_closes_selection(scripted, monkeypatch):
    def fail(*args):
        raise RuntimeError("paid fault")

    monkeypatch.setattr(LiteralLearner, "train_batch", fail)
    report = study.run()
    assert report["status"] == "incomplete" and "scores" not in report
    assert report["fit_progress"] == dict(attempts=2, completed=1, stopped=True)
    row = report["windows"][-1]
    assert not row["application"]["complete"]
    assert row["receipt"]["attempted_wakes"] == 1
    assert row["receipt"]["unreturned_work_unknown"]


@pytest.mark.parametrize("field", ["packet_digest", "last"])
def test_corrupt_pair_or_detached_state_discards_all_scores(scripted, monkeypatch, field):
    original = window.ShiftWindows.apply

    def corrupt(self, case, arm, policy):
        result = original(self, case, arm, policy)
        if case is data.CELLS[0] and arm == "learned":
            if field == "last":
                result.last["steps"] = -1
            else:
                result.record[field] = "wrong"
        return result

    monkeypatch.setattr(window.ShiftWindows, "apply", corrupt)
    report = study.run()
    assert report["status"] == "incomplete" and "scores" not in report
    assert report["selection"]["stopped"]
    assert len(report["windows"]) == (24 if field == "last" else 10)
    if field == "packet_digest":
        assert all("readout" not in r for r in report["windows"][8:])


def test_unknown_work_and_unequal_baselines_have_no_comparison():
    row = ControllerMeasures(0, 1, 2, 2, 2, 2, 0.01, 500, 0, True)
    with pytest.raises(ValueError):
        study._aggregate([row] * 7)
    with pytest.raises(ValueError):
        study._aggregate([row] * 7 + [replace(row, execution_seconds=None)])
    with pytest.raises(ValueError):
        study._difference(row, replace(row, old_before=1))


def test_non_study_row_factory_has_balanced_distinct_axes_and_signs():
    # Slot 12 lies outside every controller and evaluation source.
    x, y = data._examples(12, 0, 4, 4)
    axes = np.abs(x).argmax(axis=1)
    assert axes.tolist() == [0] * 4 + [1] * 4
    assert np.array_equal(x[np.arange(8), axes] > 0, y[:, 0])
    assert len(set(np.abs(x).max(axis=1))) == 8
    assert set(x[np.arange(8), 1 - axes]) == {-0.2, 0.2}


def test_validation_flip_rotation_includes_both_labels(scripted):
    indices: list[int] = []
    for batch in data.packets(data.VALIDATION):
        x = batch.features
        truth = x[np.arange(8), np.abs(x).argmax(axis=1)] > 0
        indices.extend(np.flatnonzero(truth != batch.targets[:, 0]))
    assert indices == [0, 3, 6, 1]


@pytest.mark.parametrize("fault", ["replay", "clock", "proof", "action"])
def test_accounting_rejects_inconsistent_window_receipt(scripted, monkeypatch, fault):
    check = window._check_receipts

    def changed(receipt, size, updates):
        if fault == "replay":
            receipt["replay_examples"] = 1
        elif fault == "clock":
            receipt["decisions"][1]["observation"]["feedback"]["arrived_at"] += 1
        elif fault == "proof":
            receipt["acknowledgement"]["proof"]["prediction_rows_attempted"] += 1
        else:
            receipt["decisions"][1]["choice"]["action_id"] = "wake1"
        check(receipt, size, updates)

    monkeypatch.setattr(window, "_check_receipts", changed)
    report = study.run()
    assert len(report["windows"]) == 1
    assert report["status"] == "incomplete" and "scores" not in report
    assert report["error"].startswith("ValueError: ")


def test_stale_matching_baseline_with_different_examples_fails(scripted, monkeypatch):
    original = window.packets

    def changed(case):
        batches = original(case)
        batches[0].features[0, 0] -= 1
        return batches

    monkeypatch.setattr(window, "packets", changed)
    report = study.run()
    assert report["status"] == "incomplete" and "payload changed" in report["error"]
    assert "receipt" not in report["windows"][0]


def test_outer_rss_ceiling_rejects_before_source(scripted, monkeypatch):
    monkeypatch.setattr(
        study, "ProcessRssSampler", lambda: ProcessRssSampler(read_rss_bytes=lambda: study.RSS + 1)
    )
    monkeypatch.setattr(study, "new_source", lambda: pytest.fail("source opened"))
    report = study.run()
    assert report["status"] == "incomplete" and not report["windows"]
    assert "max_process_rss_bytes" in report["error"]


def test_source_wiring_uses_declared_axes_and_rate_without_native_construction(monkeypatch):
    class EmptyModel:
        def __init__(self, inputs, hidden, seed):
            assert (inputs, hidden, seed) == (2, 4, 307)
            self.weight_input_hidden = np.empty((inputs, hidden))
            self.weight_hidden_output = np.empty((hidden, 1))

    def accept(model, *, learning_rate):
        assert learning_rate == 0.15
        assert model.weight_input_hidden.tolist() == [[1, -1, 0, 0], [0, 0, 1, -1]]
        assert model.weight_hidden_output[:, 0].tolist() == [0.5, -0.5, 0, 0]
        return LiteralLearner()

    monkeypatch.setattr(window, "BackpropMLP", EmptyModel)
    monkeypatch.setattr(window, "BackpropLearner", accept)
    assert isinstance(window.new_source(), LiteralLearner)

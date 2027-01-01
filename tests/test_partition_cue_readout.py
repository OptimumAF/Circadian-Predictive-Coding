"""Inert controls only. Five dummy lanes, scripted states, no solver or environment."""

from itertools import count
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_partition_cue_readout as cue
from scripted_process_memory import scripted_rss_sampler


def test_describe_does_no_work(monkeypatch, capsys):
    monkeypatch.setattr(cue, "_run", lambda: pytest.fail("unexpected work"))
    monkeypatch.setattr(cue, "_graph", lambda *_: pytest.fail("allocated graph"))
    assert cue.main(["--describe"]) == 0
    spec = json.loads(capsys.readouterr().out)
    assert spec["tiers"] == [[300, 1200, 81], [3000, 12000, 81]]
    assert spec["offsets"] == [0, 1, 7, 19] and spec["weights"] == [0.4, -0.15, 0.08, 0.05]
    assert spec["train"] == [[0, d, g] for d in (1, 2, 3) for g in (-2, 2)]
    assert spec["development"] == [[s, d, g] for s in (-1, 1) for d in (4, 6) for g in (-2, 2)]
    assert spec["train_ticks"] == 18 and spec["development_ticks"] == 48
    assert spec["graph_constructions"] == dict(
        serial=28, partition_global_validation=28, owner_graphs=84
    )
    assert "float conversion only" in spec["cue_bit_scope"]
    assert spec["caps"] == {
        "constructions": 56,
        "ticks": 264,
        "serial_projections": 132,
        "owner_projections": 396,
        "solves": 6,
        "train_predictions": 36,
        "development_predictions": 80,
        "first_steps": 80,
    }
    assert (cue.WALL_NS, cue.RSS, cue.LIMIT) == (30 * 10**9, 256 * 1024**2, 256 * 1024)
    assert not cue._action(0.0) and not cue._action(-0.0) and cue._action(1e-30) == 1


def test_only_tick_zero_can_distinguish_the_two_public_instructions():
    signs = np.array([[1, -1, 1, 1, -1], [-1, 1, 1, -1, 1]], dtype=np.float64)
    left = cue._drives(signs, -1, 6, -1)
    right = cue._drives(signs, -1, 6, 1)
    assert left.shape == right.shape == (7, 5)
    assert not np.array_equal(left[0], right[0])
    assert left[1:].tobytes() == right[1:].tobytes()
    assert np.array_equal(left[1:], np.tile(np.tanh(-0.5) * signs[0], (6, 1)))
    with pytest.raises(ValueError):
        cue._drives(signs, -1, 8, 1)


@pytest.fixture
def inert(monkeypatch):
    for key in cue.THREADS:
        monkeypatch.setenv(key, "1")
    monkeypatch.setattr(cue, "ProcessRssSampler", scripted_rss_sampler)
    monkeypatch.setattr(cue, "perf_counter_ns", count(0, 10).__next__)
    monkeypatch.setattr(cue, "TIERS", ((5, 20, 11),))
    monkeypatch.setattr(cue, "_signs", lambda n: np.ones((2, 5), dtype=np.float64))
    record = SimpleNamespace(solves=[], steps=[])
    monkeypatch.setattr(cue, "SparseRecurrence", _FakeSerial)
    monkeypatch.setattr(cue, "PartitionedRecurrence", _FakePartition)
    monkeypatch.setattr(cue, "_serial_tick", lambda graph, state, drive: np.zeros(5))
    monkeypatch.setattr(cue, "_memoryless", lambda drive: np.zeros(5))

    def solve(gram, labels):
        record.solves.append((gram.copy(), labels.copy()))
        return np.zeros(6)

    class Stepper:
        def __init__(self, start, goal):
            assert len(record.solves) == 3
            assert start in (-1, 1) and goal in (-2, 2)
            self.start, self.goal = start, goal

        def step(self, action):
            record.steps.append(action)
            position = self.start + (1 if action else -1)
            done = position == self.goal
            return SimpleNamespace(
                observation=(position / 2, 111.0), terminal=done, reward=float(done)
            )

    monkeypatch.setattr(cue.np.linalg, "solve", solve)
    monkeypatch.setattr(cue, "LineNavigation", Stepper)
    return record


class _FakeSerial:
    def __init__(self, width, src, dst, weights):
        assert width == 5 and len(src) == len(dst) == len(weights) == 20
        self.edges = 20
        self.storage_bytes = 480


class _FakePartition:
    def __init__(self, width, src, dst, weights, drives, initial, *, owners):
        assert width == 5 and owners == 3 and not initial.any()
        assert len(drives) <= 7
        self.rows = len(drives)
        self.graph_bytes = 480
        self.remote_edges = 11
        self.state = np.zeros(5)
        self.next_tick = 0

    def advance(self):
        assert self.next_tick < self.rows
        self.next_tick += 1


def test_inert_matrix_charges_every_arm_and_keeps_ties(inert, tmp_path, monkeypatch):
    path = tmp_path / "receipt.json"
    assert cue.main(["--output", str(path)]) == 0
    receipt = json.loads(path.read_bytes())
    assert receipt["status"] == "complete"
    (tier,) = receipt["results"]
    assert tier["phase_counts"] == {"train": 18, "development": 48}
    assert tier["verified_ticks"] == 66
    assert tier["logical_crossing_bytes"] == 66 * 11 * 8
    assert tier["serial_projections"] == dict(attempted_upper_bound=66, confirmed=66)
    assert tier["partition_projections"] == dict(attempted_upper_bound=198, confirmed=198)
    assert tier["logical_crossing_bytes_upper_bound"] == tier["logical_crossing_bytes"]
    assert tier["graph_bytes"] == 480
    assert tier["fits"] == tier["solves"] == dict(attempted=3, returned=3)
    assert tier["train_predictions"] == dict(attempted=18, returned=18)
    assert tier["development_predictions"] == dict(attempted=40, returned=40)
    assert len(inert.solves) == 3
    for gram, y in inert.solves:
        assert np.array_equal(gram, 0.01 * np.eye(6))
        assert y.tolist() == [-1, 1] * 3
    assert len(inert.steps) == 40
    assert tier["methods"]["zero"]["correct"] == 4
    assert tier["methods"]["cue_bit"]["correct"] == 8
    for key in ("serial", "partition", "memoryless"):
        arm = tier["methods"][key]
        assert arm["train_scores"] == [0.0] * 6 and arm["train_mse"] == 1
        assert arm["correct"] == 4 and arm["both_correct"] == 0
        assert [step["action"] for step in arm["decisions"]] == [0] * 8
    for name, cap in receipt["per_tier_calls"].items():
        phase = tier["costs"][name]
        assert phase == {"attempted": cap, "returned": cap, "ns": [10] * cap}
    assert tier["tick_rates"] == {"serial": 1e8, "partition": 1e8}
    assert tier["elapsed_calls_ns"] == 10 * sum(receipt["per_tier_calls"].values())
    assert [episode["verified"] for episode in tier["episodes"]] == [
        2,
        2,
        3,
        3,
        4,
        4,
        5,
        5,
        7,
        7,
        5,
        5,
        7,
        7,
    ]
    monkeypatch.setattr(cue, "_run", lambda: pytest.fail("existing path launched work"))
    with pytest.raises(SystemExit):
        cue.main(["--output", str(path)])


def rejected():
    data, ok = cue._run()
    report = json.loads(data)
    assert not ok and report["status"] == "incomplete" and len(data) <= cue.LIMIT
    assert all("tick_rates" not in tier for tier in report["results"])
    return report


@pytest.mark.parametrize("failure", ["serial", "owner", "state", "tick", "nonfinite"])
def test_backend_errors_stop_before_any_fit(inert, monkeypatch, failure):
    def bad_advance(runner):
        if failure == "owner":
            raise ValueError("private string")
        runner.next_tick += 1 if failure != "tick" else 2
        if failure == "state":
            runner.state[1] = -0.0
        if failure == "nonfinite":
            runner.state[0] = np.inf

    if failure == "serial":
        monkeypatch.setattr(cue, "_serial_tick", lambda *_: 1 / 0)
    monkeypatch.setattr(_FakePartition, "advance", bad_advance)
    result = rejected()
    assert not inert.steps and not inert.solves and "private string" not in str(result)
    tier = result["results"][0]
    if failure in ("serial", "owner"):
        phase = "serial_tick" if failure == "serial" else "partition_tick"
        assert tier["costs"][phase] == {"attempted": 1, "returned": 0, "ns": [10]}
    if failure == "owner":
        assert tier["partition_projections"] == dict(attempted_upper_bound=3, confirmed=0)
        assert (
            tier["logical_crossing_bytes_upper_bound"] == 88 and tier["logical_crossing_bytes"] == 0
        )
    assert tier["verified_ticks"] == 0


@pytest.mark.parametrize("failure", ["solve", "score", "step", "oversize", "late"])
def test_retain_charges_and_forbid_retry_on_late_failure(inert, monkeypatch, failure):
    if failure == "solve":
        solve = cue.np.linalg.solve

        def fail_last(gram, labels):
            if len(inert.solves) == 2:
                raise ValueError("last solve refused")
            return solve(gram, labels)

        monkeypatch.setattr(cue.np.linalg, "solve", fail_last)
    if failure == "score":
        monkeypatch.setattr(cue, "_score", lambda *_: float("nan"))
    if failure == "step":
        monkeypatch.setattr(cue.LineNavigation, "step", lambda *_: 1 / 0)
    if failure == "oversize":
        encode = cue._encode
        monkeypatch.setattr(
            cue,
            "_encode",
            lambda row: encode(row) + (b" " * cue.LIMIT if row["status"] == "complete" else b""),
        )
    if failure == "late":
        guard = cue._Meter.guard

        def late(meter):
            guard(meter)
            if meter.report["phase"] == "finalize":
                raise cue._Refused("time limit")

        monkeypatch.setattr(cue._Meter, "guard", late)
    result = rejected()
    costs = result["results"][0]["costs"]
    if failure == "solve":
        assert (
            result["results"][0]["fits"]
            == result["results"][0]["solves"]
            == dict(attempted=3, returned=2)
        )
        assert len(inert.solves) == 2 and not inert.steps
        assert costs["serial_fit"]["returned"] == costs["partition_fit"]["returned"] == 1
        assert costs["memoryless_fit"]["attempted"] == 1
        assert costs["memoryless_fit"]["returned"] == 0
    if failure == "step":
        assert costs["step"]["attempted"] == 1 and costs["step"]["returned"] == 0
    if failure in ("late", "oversize"):
        assert len(inert.steps) == 40


def test_preflight_and_scope_refusals(inert, monkeypatch, tmp_path):
    monkeypatch.delenv(cue.THREADS[0])
    assert rejected()["results"] == []
    assert not inert.solves
    for options in ([], ["--width", "300"], ["--describe", "--output", str(tmp_path / "invalid")]):
        with pytest.raises(SystemExit):
            cue.main(options)
    assert not (tmp_path / "invalid").exists()


def test_cap_refuses_an_extra_fit_before_calling_the_solver(inert):
    report = {**cue.describe(), "results": [{"costs": {}}]}
    with scripted_rss_sampler(interval_seconds=0.005) as sampler:
        meter = cue._Meter(report, sampler)
        meter.call("memoryless_fit", lambda: None)
        with pytest.raises(cue._Refused, match="work cap"):
            meter.call("memoryless_fit", lambda: pytest.fail("fit retry"))
    assert not inert.steps and not inert.solves
    assert report["results"][0]["costs"]["memoryless_fit"]["attempted"] == 1


def test_sampled_peak_refuses_before_any_backend(inert, monkeypatch):
    monkeypatch.setattr(cue, "RSS", 127 * 1024**2)
    receipt = rejected()
    assert receipt["results"] == [] and receipt["reason"] == "RSS limit"
    assert not inert.solves and not inert.steps


def test_wrong_layout_cannot_switch_to_a_serial_fallback(inert, monkeypatch):
    monkeypatch.setattr(cue, "TIERS", ((5, 20, 12),))
    receipt = rejected()
    assert receipt["reason"] == "partition graph mismatch"
    costs = receipt["results"][0]["costs"]
    assert costs["partition_setup"]["returned"] == 1 and "partition_tick" not in costs
    assert not inert.solves and not inert.steps


def test_reject_independent_head_drift_before_dev(inert, monkeypatch):
    original = cue._fit

    def mismatch(rows, labels, solve):
        result = original(rows, labels, solve)
        if len(inert.solves) == 2:
            result = result.copy()
            result[0] = 0.25
        return result

    monkeypatch.setattr(cue, "_fit", mismatch)
    report = rejected()
    assert report["reason"] == "head differs" and not inert.steps
    assert report["results"][0]["verified_ticks"] == 18


def test_reject_score_drift_before_first_motion(inert, monkeypatch):
    score = cue._score
    calls = 0

    def change_second_score(*args):
        nonlocal calls
        calls += 1
        return 0.25 if calls == 20 else score(*args)

    monkeypatch.setattr(cue, "_score", change_second_score)
    report = rejected()
    assert report["reason"] == "decision differs" and not inert.steps


def test_late_time_guard_keeps_the_returned_tick(inert, monkeypatch):
    original = cue._serial_tick

    def late(*args):
        state = original(*args)
        monkeypatch.setattr(cue, "WALL_NS", 1)
        return state

    monkeypatch.setattr(cue, "_serial_tick", late)
    result = rejected()
    phase = result["results"][0]["costs"]["serial_tick"]
    assert phase == dict(attempted=1, returned=1, ns=[10])
    assert result["reason"] == "time limit" and not inert.solves


def test_invalid_returned_solution_is_charged_without_using_it(inert, monkeypatch):
    monkeypatch.setattr(cue.np.linalg, "solve", lambda *_: np.full(6, np.inf))
    receipt = rejected()
    tier = receipt["results"][0]
    assert tier["solves"] == dict(attempted=1, returned=1)
    assert tier["fits"] == dict(attempted=1, returned=0)
    assert "serial_train_score" not in tier["costs"]
    assert not inert.steps


def test_cooperative_fit_cap_blocks_a_fourth_solve(inert):
    report = {**cue.describe(), "results": [{"solves": dict(attempted=3, returned=3)}]}
    meter = cue._Meter(report, None)
    with pytest.raises(cue._Refused, match="solve cap"):
        meter.solve(None, None)
    assert not inert.solves


def test_unresolved_constant_score_is_retained(inert, monkeypatch):
    call = cue._Meter.call

    def quantize_controls(meter, name, fn, *args):
        if name != "zero_development_score":
            return call(meter, name, fn, *args)
        with monkeypatch.context() as patch:
            clock = cue.perf_counter_ns
            reading = clock()
            patch.setattr(cue, "perf_counter_ns", lambda: reading)
            return call(meter, name, fn, *args)

    monkeypatch.setattr(cue._Meter, "call", quantize_controls)
    data, ok = cue._run()
    receipt = json.loads(data)
    assert receipt["clock"]["monotonic"] and receipt["clock"]["resolution"] > 0
    assert ok
    tier = receipt["results"][0]
    assert tier["below_resolution"]["zero_development_score"] == 8
    assert tier["costs"]["zero_development_score"]["ns"] == [0] * 8
    assert tier["tick_rates"]["serial"] > 0


def test_all_calls_below_resolution_never_report_rates(inert, monkeypatch):
    monkeypatch.setattr(cue, "perf_counter_ns", lambda: 10)
    receipt = rejected()
    assert receipt["reason"] == "unresolved tick duration"
    assert receipt["results"][0]["below_resolution"]["partition_tick"] == 66


def test_negative_delta_stops_at_first_phase(inert, monkeypatch):
    readings = iter([0, 10, 20, 50, 40, 60])
    monkeypatch.setattr(cue, "perf_counter_ns", readings.__next__)
    report = rejected()
    assert report["reason"] == "invalid clock" and not inert.solves
    assert report["results"][0]["costs"]["graph"] == dict(attempted=1, returned=1, ns=[-10])


def test_bad_memoryless_score_blocks_all_moves_in_that_case(inert, monkeypatch):
    original = cue._score
    attempts = 0

    def bad_baseline(*args):
        nonlocal attempts
        attempts += 1
        return float("inf") if attempts == 21 else original(*args)

    monkeypatch.setattr(cue, "_score", bad_baseline)
    report = rejected()
    assert report["reason"] == "nonfinite score"
    assert report["results"][0]["development_predictions"] == dict(attempted=5, returned=5)
    assert not inert.steps

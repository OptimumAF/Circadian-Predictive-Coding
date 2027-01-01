"""Paired receipt controls. Only invented prefixes and five-lane scripted states."""

from dataclasses import dataclass
from itertools import count
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_dense_cue_readout as cue


@dataclass(frozen=True)
class _Sample:
    pid: int = 1
    start_bytes: int = 100
    peak_bytes: int = 128
    sample_count: int = 1
    interval_seconds: float = 0.005


class _Sampler:
    """No process reader, background worker or elapsed-time probe."""

    def __init__(self, *, interval_seconds):
        assert interval_seconds == 0.005

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def sample(self):
        return 110

    def snapshot(self):
        return _Sample()


@pytest.fixture
def inert(monkeypatch):
    for name in cue.THREADS:
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(cue, "ProcessRssSampler", _Sampler)
    monkeypatch.setattr(cue, "platform", SimpleNamespace(python_version=lambda: "scripted"))
    monkeypatch.setattr(cue, "perf_counter_ns", count(0, 10).__next__)
    monkeypatch.setattr(
        cue,
        "get_clock_info",
        lambda *_: SimpleNamespace(monotonic=True, resolution=1e-9, implementation="scripted"),
    )
    monkeypatch.setattr(cue, "TIERS", ((5, 20),))
    # Invented prefixes keep the fixed split totals without the public task.
    monkeypatch.setattr(cue, "TRAIN", tuple((7, 2, goal) for goal in (-2, 2) * 3))
    monkeypatch.setattr(cue, "DEV", tuple((9, 5, goal) for goal in (-2, 2) * 4))
    seen = SimpleNamespace(graphs=[], setups=[], solves=[], steps=[], ticks=[], scores=[])

    def graph(width):
        assert width == 5
        arrays = (np.zeros(20, dtype=np.int64), np.ones(20, dtype=np.int64), np.zeros(20))
        seen.graphs.append(arrays)
        return (*arrays, np.zeros((2, 5)))

    class Serial:
        def __init__(self, width, src, dst, weights):
            assert width == 5
            seen.setups.append((src, dst, weights))
            self.edges, self.storage_bytes = 20, 480

    def dense(width, src, dst, weights):
        assert width == 5
        seen.setups.append((src, dst, weights))
        return np.zeros((5, 5))

    def drives(signs, start, delay, cue_sign):
        assert signs.shape == (2, 5)
        assert (start, delay) in ((7, 2), (9, 5))
        assert cue_sign in (-1, 1)
        return np.zeros((delay + 1, 5))

    def tick(backend, state, drive):
        seen.ticks.append("serial" if isinstance(backend, Serial) else "dense")
        assert state.shape == drive.shape == (5,)
        return np.zeros(5)

    def solve(gram, labels):
        assert gram.shape == (6, 6) and labels.tolist() == [-1, 1] * 3
        seen.solves.append(labels.tolist())
        return np.zeros(6)

    def fit(rows, labels, solve):
        assert len(rows) == 6 and all(row.shape == (5,) for row in rows)
        assert not seen.steps
        return solve(np.zeros((6, 6)), labels)

    def score(head, state):
        assert head.shape == (6,) and state.shape == (5,)
        seen.scores.append(head)
        return 0.0

    def step(start, goal, action):
        assert len(seen.solves) == 2 and start == 9
        seen.steps.append((start, goal, action))
        return dict(position=0, terminal=False, reward=0.0)

    monkeypatch.setattr(cue, "_graph", graph)
    monkeypatch.setattr(cue, "SparseRecurrence", Serial)
    monkeypatch.setattr(cue, "_dense", dense)
    monkeypatch.setattr(cue, "_drives", drives)
    monkeypatch.setattr(cue, "_serial_tick", tick)
    monkeypatch.setattr(cue, "_dense_tick", tick)
    monkeypatch.setattr(cue.np.linalg, "solve", solve)
    monkeypatch.setattr(cue, "_fit", fit)
    monkeypatch.setattr(cue, "_score", score)
    monkeypatch.setattr(cue, "_step", step)
    return seen


def _refusal():
    data, complete = cue._run()
    report = json.loads(data)
    assert not complete and report["status"] == "incomplete"
    assert len(data) <= cue.LIMIT
    for row in report["results"]:
        assert "tick_rates" not in row and "maximum_absolute_error" not in row
        for method in row["methods"].values():
            assert {"accuracy", "correct", "both_correct", "train_mse", "endpoints"}.isdisjoint(
                method
            )
    return report


def test_declaration_is_inert_without_a_selectable_arm(inert, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cue, "_run", lambda: pytest.fail("unexpected work"))
    assert cue.main(["--describe"]) == 0
    spec = json.loads(capsys.readouterr().out)
    assert spec["methods"] == ["serial", "dense"]
    assert (spec["atol"], spec["rtol"], spec["reference"]) == (1e-12, 1e-12, "serial")
    assert spec["caps"] == dict(
        constructions=4,
        ticks=264,
        trace_writes=264,
        paired_ticks=132,
        solves=4,
        train_predictions=24,
        development_predictions=32,
        first_steps=32,
    )
    assert not inert.graphs and not inert.steps
    path = tmp_path / "refused.json"
    for options in ([], ["--backend", "dense"], ["--describe", "--output", str(path)]):
        with pytest.raises(SystemExit):
            cue.main(options)
    assert not path.exists()


def test_one_input_pair_charges_both_traces_and_keeps_zero_ties(inert, tmp_path):
    path = tmp_path / "receipt.json"
    assert cue.main(["--output", str(path)]) == 0
    report = json.loads(path.read_bytes())
    assert report["status"] == "complete"
    (tier,) = report["results"]
    assert tier["verified_ticks"] == 66
    assert tier["phase_counts"] == {"train": 18, "development": 48}
    assert (tier["sparse_bytes"], tier["dense_bytes"]) == (480, 200)
    assert len(inert.graphs) == 1 and len(inert.setups) == 2
    for args in inert.setups:
        for given, original in zip(args, inert.graphs[0], strict=True):
            assert given is original
    assert inert.ticks == ["serial", "dense"] * 66
    assert tier["solves"] == tier["fits"] == dict(attempted=2, returned=2)
    assert len(inert.solves) == 2 and len(inert.steps) == 16 and len(inert.scores) == 28
    assert tier["train_predictions"] == dict(attempted=12, returned=12)
    assert tier["development_predictions"] == dict(attempted=16, returned=16)
    assert tier["trace_write_bytes"] == {
        name: dict(attempted=66 * 5 * 8, returned=66 * 5 * 8) for name in ("serial", "dense")
    }
    assert set(tier["methods"]) == {"serial", "dense"}
    for method in tier["methods"].values():
        assert method["train_scores"] == [0.0] * 6
        assert method["train_mse"] == 1 and method["correct"] == 4 and method["both_correct"] == 0
        assert [move["action"] for move in method["decisions"]] == [0] * 8
    expected = {"graph": 1, "drives": 14, "step": 16, "compare": 66}
    for name in ("serial", "dense"):
        expected.update(
            {
                name + "_setup": 1,
                name + "_tick": 66,
                name + "_trace": 66,
                name + "_fit": 1,
                name + "_train_score": 6,
                name + "_development_score": 8,
            }
        )
    assert report["per_tier_calls"] == expected
    assert tier["elapsed_calls_ns"] == 10 * sum(expected.values())
    for name, cap in expected.items():
        assert tier["costs"][name] == dict(attempted=cap, returned=cap, ns=[10] * cap)
    assert tier["tick_rates"] == {"serial": 1e8, "dense": 1e8}
    old = path.read_bytes()
    with pytest.raises(SystemExit):
        cue.main(["--output", str(path)])
    assert path.read_bytes() == old and len(inert.graphs) == 1


@pytest.mark.parametrize("fault", ["tick", "state", "nonfinite", "head", "solve"])
def test_first_refusal_keeps_paid_prefix_and_blocks_development(inert, monkeypatch, fault):
    def dense(*args):
        if fault == "tick":
            raise RuntimeError("private backend failure")
        state = np.zeros(5)
        if fault in ("state", "nonfinite"):
            state[2] = 0.125 if fault == "state" else np.nan
        return state

    monkeypatch.setattr(cue, "_dense_tick", dense)
    if fault in ("solve", "head"):
        solve = cue.np.linalg.solve

        def second(gram, labels):
            if inert.solves and fault == "solve":
                raise ValueError("private solve failure")
            result = solve(gram, labels)
            if len(inert.solves) == 2:
                result[2] = 0.5
            return result

        monkeypatch.setattr(cue.np.linalg, "solve", second)
    report = _refusal()
    tier = report["results"][0]
    assert "private" not in str(report) and not inert.steps
    if fault in ("solve", "head"):
        assert tier["verified_ticks"] == 18
        assert tier["solves"] == dict(attempted=2, returned=1 if fault == "solve" else 2)
        assert tier["costs"]["dense_fit"]["attempted"] == 1
    else:
        assert not inert.solves and tier["verified_ticks"] == 0
        assert tier["costs"]["dense_tick"] == dict(
            attempted=1, returned=int(fault != "tick"), ns=[10]
        )
        assert tier["costs"]["serial_tick"]["returned"] == 1
    if fault in ("state", "head"):
        assert report["reason"] == f"{fault} differs"
        difference = tier["discrepancy"]
        assert difference["field"] == fault and difference["index"] == 2
        assert difference["serial"] == 0.0
        assert difference["dense"] == (0.125 if fault == "state" else 0.5)


@pytest.mark.parametrize("fault", ["train score", "development score", "action", "step"])
def test_tolerance_does_not_excuse_action_or_outcome_drift(inert, monkeypatch, fault):
    original_score, original_step = cue._score, cue._step

    def score(*args):
        value = original_score(*args)
        if len(inert.scores) == 7 and fault == "train score":
            return 0.25
        if len(inert.scores) == 14:
            if fault == "development score":
                return 0.25
            if fault == "action":
                return 1e-14
        return value

    def step(*args):
        value = original_step(*args)
        if fault == "step" and len(inert.steps) == 2:
            value["reward"] = 1.0
        return value

    monkeypatch.setattr(cue, "_score", score)
    monkeypatch.setattr(cue, "_step", step)
    receipt = _refusal()
    assert receipt["reason"] == fault + " differs"
    assert len(inert.steps) == (2 if fault == "step" else 0)
    row = receipt["results"][0]
    assert row["discrepancy"]["field"] == fault
    if fault == "step":
        for method in row["methods"].values():
            assert len(method["decisions"]) == 1
    elif fault == "action":
        assert row["discrepancy"]["actions"] == {"serial": 0, "dense": 1}
        assert row["episodes"][-1]["scores"] == {"serial": 0.0, "dense": 1e-14}
    elif fault == "train score":
        assert row["methods"]["dense"]["train_scores"][0] == 0.25
        assert row["verified_ticks"] == 18


def test_failed_final_guard_withholds_completed_comparisons(inert, monkeypatch):
    original = cue._Meter.guard

    def late(meter):
        original(meter)
        if meter.report["phase"] == "finalize":
            raise cue._Refused("time limit")

    monkeypatch.setattr(cue._Meter, "guard", late)
    receipt = _refusal()
    row = receipt["results"][0]
    assert row["verified_ticks"] == 66 and row["costs"]["step"]["returned"] == 16
    assert len(inert.steps) == 16 and receipt["reason"] == "time limit"


def test_sampled_peak_blocks_the_first_setup(inert, monkeypatch):
    monkeypatch.setattr(cue, "RSS", 127)
    receipt = _refusal()
    assert receipt["reason"] == "RSS limit" and receipt["results"] == []
    assert not inert.graphs and not inert.solves and not inert.steps


def test_subthreshold_drift_keeps_distinct_trace_receipts(inert, monkeypatch):
    def close(*args):
        return np.full(5, 1e-14)

    monkeypatch.setattr(cue, "_dense_tick", close)
    encoded, complete = cue._run()
    assert complete and len(inert.steps) == 16
    (tier,) = json.loads(encoded)["results"]
    assert tier["maximum_absolute_error"]["state"] == 1e-14
    assert all(
        episode["dense_trace_sha256"] != episode["serial_trace_sha256"]
        for episode in tier["episodes"]
    )


@pytest.mark.parametrize("fault", ["thread", "backend", "geometry", "duration", "output"])
def test_admission_accounting_and_output_fail_closed(inert, monkeypatch, fault):
    if fault == "thread":
        monkeypatch.delenv(cue.THREADS[0])
    elif fault == "backend":
        monkeypatch.setattr(cue, "_dense", lambda *args: np.zeros((5, 4)))
    elif fault == "geometry":
        monkeypatch.setattr(cue, "TIERS", ((5, 21),))
    elif fault == "duration":
        monkeypatch.setattr(cue, "perf_counter_ns", lambda: 10)
    else:
        encode = cue._encode

        def oversized(report):
            return encode(report) + (b" " * cue.LIMIT if report["status"] == "complete" else b"")

        monkeypatch.setattr(cue, "_encode", oversized)
    report = _refusal()
    if fault in ("thread", "geometry"):
        assert not inert.graphs and not inert.setups
    elif fault == "backend":
        assert not inert.ticks and report["results"][0]["costs"]["dense_setup"]["returned"] == 1
    else:
        assert len(inert.steps) == 16
        assert report["results"][0]["costs"]["dense_tick"]["returned"] == 66
        assert report["reason"] == (
            "output limit" if fault == "output" else "unresolved tick duration"
        )


def test_extra_attempts_refuse_before_entering_any_port(inert):
    tier = dict(costs={}, solves=dict(attempted=2, returned=2))
    report = {**cue.describe(), "results": [tier]}
    meter = cue._Meter(report, _Sampler(interval_seconds=0.005))
    meter.call("dense_setup", lambda: None)
    with pytest.raises(cue._Refused, match="work cap"):
        meter.call("dense_setup", lambda: pytest.fail("reconstructed backend"))
    with pytest.raises(cue._Refused, match="solve cap"):
        meter.solve(None, None)
    assert tier["costs"]["dense_setup"] == dict(attempted=1, returned=1, ns=[10])
    assert not inert.solves and not inert.steps


def test_clock_reversal_retains_the_returned_call_before_refusal(inert, monkeypatch):
    tier: dict[str, dict[str, object]] = {"costs": {}}
    report = {**cue.describe(), "results": [tier]}
    readings = iter([0, 10, 40, 30])
    monkeypatch.setattr(cue, "perf_counter_ns", readings.__next__)
    meter = cue._Meter(report, _Sampler(interval_seconds=0.005))
    with pytest.raises(cue._Refused, match="invalid clock"):
        meter.call("graph", lambda: None)
    assert tier["costs"]["graph"] == dict(attempted=1, returned=1, ns=[-10])
    assert not inert.graphs and not inert.ticks and not inert.steps
